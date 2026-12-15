"""OPA lattice export and import."""
import ast
import math
import re
from pathlib import Path

from ..CSLattice import CSLattice
from ..Drift import Drift
from ..HBend import HBend
from ..Octupole import Octupole
from ..Quadrupole import Quadrupole
from ..Sextupole import Sextupole
from ..components import Mark
from ..globalvars import refEnergy, set_ref_energy


# OPA represents a thin multipole as a zero-length ``multipole`` element.
# The reader converts it to a short thick element and takes the length from
# the adjacent drift(s); no negative-length drift is ever created.
THIN_MULTIPOLE_LENGTH = 1e-3  # 1 mm


def _format_drift(ele):
    return [f'{ele.name:6}: drift, l = {ele.length:.6f};\r\n']


def _format_quad(ele):
    return [f'{ele.name:6}: quadrupole, l = {ele.length:.6f}, k = {ele.k1:.6f};\r\n']


def _format_bend(ele):
    return [f'{ele.name:6}: bending, l = {ele.length:.6f}, t = {ele.theta * 180 / math.pi:.6f}, k '
            f'= {ele.k1:.6f}, t1 = {ele.theta_in * 180 / math.pi:.6f}, t2 = '
            f'{ele.theta_out * 180 / math.pi:.6f}, gap = {ele.gap};\r\n']


def _format_sext(ele):
    return [f'{ele.name:6}: sextupole, l = {ele.length:.6f}, k = {ele.k2 / 2:.6f}, n = 4;\r\n']


def _format_oct(ele):
    """Write an octupole as a drift - multipole - drift sequence (OPA has no octupole)."""
    return [
        f'{ele.name + "_d":6}: drift, l = {ele.length / ele.n_slices / 2:.6f};\r\n',
        f'{ele.name + "_k":6}: multipole, n = 4, k = {ele.k3 * ele.length / ele.n_slices / 6:.6f};\r\n',
        f'{ele.name}_slice: {ele.name}_d, {ele.name}_k, {ele.name}_d;\r\n',
        f'{ele.name}: {ele.n_slices}*{ele.name}_slice;\r\n',
    ]


# Order of this tuple also defines the order of the tables in the .opa file.
_FORMATTERS = (
    (Drift, _format_drift),
    (Quadrupole, _format_quad),
    (HBend, _format_bend),
    (Sextupole, _format_sext),
    (Octupole, _format_oct),
)


def output_opa_file(lattice: CSLattice, file_name=None):
    """output .opa file for OPA (https://ados.web.psi.ch/opa/), the suffix '.opa' will be added to the end of the file name.
    If file_name is None, the lattice name will be used as the file name."""
    file_name = f'{lattice.name}.opa' if file_name is None else file_name + '.opa'

    sequence = []                       # every element, duplicates included
    defined = set()                     # names already written to the table
    tables = {cls: [] for cls, _ in _FORMATTERS}

    for ele in lattice.elements:
        for cls, formatter in _FORMATTERS:
            if isinstance(ele, cls):
                sequence.append(ele.name)
                if ele.name not in defined:
                    defined.add(ele.name)
                    tables[cls].extend(formatter(ele))
                break

    blocks = [''.join(tables[cls]) for cls, _ in _FORMATTERS if tables[cls]]
    lines = [f'energy = {refEnergy() / 1000: 6f};\r\n',
             '\r\n\r\n{------ table of elements -----------------------------}\r\n\r\n',
             '\r\n'.join(blocks),
             '\r\n\r\n{------ table of segments --------------------------}\r\n\r\n']
    if lattice.n_periods == 1:
        lines.append(f'ring : {", ".join(sequence)};\r\n')
    else:
        lines.append(f'cell : {", ".join(sequence)};\r\n')
        lines.append(f'ring : {lattice.n_periods}*cell;\r\n')

    with open(file_name, 'w', encoding='utf-8') as file:
        file.writelines(lines)


# ---------------------------------------------------------------------------
# OPA reader
# ---------------------------------------------------------------------------

_COMMENT_RE = re.compile(r'\{.*?\}', re.DOTALL)
_REPEAT_RE = re.compile(r'^\s*(\d+)\s*\*\s*(.+?)\s*$')

_OPA_TYPES = {
    'drift', 'driftspace',
    'quadrupole', 'quad',
    'bending', 'bend', 'sbend', 'rbend',
    'sextupole', 'sext',
    'octupole', 'oct',
    'multipole',
    'combined',
    'monitor', 'marker', 'instrument',
    'undulator', 'kicker', 'hcorr', 'vcorr',
    'solenoid', 'rf', 'rfcavity', 'cavity',
}

_ZERO_LENGTH_TYPES = {'monitor', 'marker', 'instrument'}


def _parse_number(text, where='value'):
    """Parse an OPA numeric value (literal or simple arithmetic expression)."""
    text = text.strip()
    if not text:
        raise ValueError(f'empty numeric value for {where}')

    text_for_float = re.sub(r'(?<=[0-9.])[dD](?=[+-]?[0-9])', 'e', text)
    try:
        return float(text_for_float)
    except ValueError:
        pass

    try:
        tree = ast.parse(text, mode='eval')
    except SyntaxError as exc:
        raise ValueError(f'invalid numeric value for {where}: {text!r}') from exc

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = _eval(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return left ** right
        if isinstance(node, ast.Name) and node.id.lower() in ('pi', 'e'):
            return math.pi if node.id.lower() == 'pi' else math.e
        raise ValueError(f'invalid numeric value for {where}: {text!r}')

    return _eval(tree)


def _parse_value(text, where='value'):
    """Parse an OPA parameter value, falling back to a stripped string."""
    try:
        return _parse_number(text, where=where)
    except ValueError:
        return text.strip()


def _strip_comments(text):
    """Remove OPA ``{ ... }`` comments, including multi-line comments."""
    return _COMMENT_RE.sub('', text)


def _parse_opa_text(text):
    """Return ``(element_defs, segment_defs, energy)`` from OPA text."""
    element_defs = {}
    segment_defs = {}
    energy = None

    for statement in _strip_comments(text).split(';'):
        statement = statement.strip()
        if not statement:
            continue

        colon = statement.find(':')
        equal = statement.find('=')
        is_definition = colon != -1 and (equal == -1 or colon < equal)
        if is_definition:
            name, rhs = statement.split(':', 1)
            name = name.strip()
            tokens = [token.strip() for token in rhs.split(',') if token.strip()]
            if not name or not tokens:
                continue

            kind = tokens[0].strip().lower()
            is_element = kind in _OPA_TYPES or any('=' in token for token in tokens[1:])
            if is_element:
                params = {}
                for token in tokens[1:]:
                    if '=' not in token:
                        raise ValueError(f'cannot parse parameter {token!r} of element {name!r}')
                    key, value = token.split('=', 1)
                    key = key.strip().lower()
                    params[key] = _parse_value(value, where=f'{name}.{key}')
                element_defs[name] = {'type': kind, 'params': params}
            else:
                segment_defs[name] = tokens
        elif '=' in statement:
            key, value = statement.split('=', 1)
            if key.strip().lower() == 'energy':
                energy = _parse_number(value, where='energy')

    return element_defs, segment_defs, energy


def _split_repetition(token):
    """Parse ``N*name`` (spaces allowed) into ``(N, name)``."""
    factor = 1
    base = token.strip()
    while True:
        match = _REPEAT_RE.match(base)
        if match is None:
            break
        factor *= int(match.group(1))
        base = match.group(2).strip()
    return factor, base


def _expand_segment(name, element_defs, segment_defs, stack=()):
    """Recursively expand a segment into a list of element names."""
    if name in stack:
        cycle = ' -> '.join(stack + (name,))
        raise ValueError(f'cyclic OPA segment definition: {cycle}')
    if name not in segment_defs:
        raise ValueError(f'unknown OPA segment {name!r}')

    result = []
    child_stack = stack + (name,)
    for token in segment_defs[name]:
        factor, base = _split_repetition(token)
        if factor == 0:
            continue
        if base in element_defs:
            result.extend([base] * factor)
        elif base in segment_defs:
            result.extend(_expand_segment(base, element_defs, segment_defs, child_stack) * factor)
        else:
            raise ValueError(
                f'unknown element or segment {base!r} referenced in segment {name!r}')
    return result


def _select_segment(segment_defs, segment):
    """Select the OPA segment to read and detect ``ring : N*cell``."""
    if segment is None:
        if 'ring' in segment_defs:
            segment = 'ring'
        elif segment_defs:
            segment = next(reversed(segment_defs))
        else:
            raise ValueError('the OPA file defines no segments')

    if segment not in segment_defs:
        available = ', '.join(segment_defs) or '<none>'
        raise ValueError(f'OPA segment {segment!r} not found; available: {available}')

    tokens = segment_defs[segment]
    if len(tokens) == 1:
        factor, base = _split_repetition(tokens[0])
        if factor > 1 and base in segment_defs:
            return base, factor
    return segment, 1


def _make_occurrences(names, element_defs):
    """Create independent element occurrences from an expanded name list."""
    occurrences = []
    for name in names:
        definition = element_defs.get(name)
        if definition is None:
            raise ValueError(f'unknown OPA element {name!r}')
        occurrences.append({
            'name': name,
            'type': definition['type'],
            'params': dict(definition['params']),
        })
    return occurrences


def _number_param(params, key, default=0.0):
    value = params.get(key, default)
    if isinstance(value, str):
        value = _parse_number(value, where=key)
    return float(value)


def _aperture_m(params, key):
    """OPA apertures are mm half-apertures; the library uses metres."""
    if key not in params:
        return 10.0
    return _number_param(params, key) * 1e-3


def _n_slices(params, default):
    """Return a positive integer slice count from an OPA ``n`` parameter."""
    return max(1, int(round(_number_param(params, 'n', default))))


def _neighbor_drift(occurrences, index, step):
    """Find the nearest drift, skipping zero-length monitor-like elements."""
    position = index + step
    while 0 <= position < len(occurrences):
        kind = occurrences[position]['type']
        if kind == 'drift':
            return position
        if kind in _ZERO_LENGTH_TYPES:
            position += step
            continue
        # Do not borrow across another multipole or a finite-length element:
        # that would make the result depend on conversion order.
        return None
    return None


def _absorb_length(occurrences, index, length, name):
    """Take ``length`` metres from the adjacent drift(s), never going negative."""
    previous_index = _neighbor_drift(occurrences, index, -1)
    next_index = _neighbor_drift(occurrences, index, 1)
    previous = occurrences[previous_index] if previous_index is not None else None
    following = occurrences[next_index] if next_index is not None else None

    previous_available = (
        _number_param(previous['params'], 'l', 0.0) if previous is not None else 0.0)
    next_available = (
        _number_param(following['params'], 'l', 0.0) if following is not None else 0.0)

    if previous_available + next_available + 1e-12 < length:
        raise ValueError(
            f"cannot convert thin multipole {name!r} to a {length * 1e3:g} mm "
            f"thick element: adjacent drift length is only "
            f"{previous_available + next_available:g} m")

    # Prefer a symmetric split; fall back to taking everything from one side.
    take_previous = min(previous_available, length / 2.0)
    take_next = min(next_available, length - take_previous)
    if take_previous + take_next + 1e-12 < length:
        take_previous = min(previous_available, length - take_next)
    if take_previous + take_next + 1e-12 < length:
        raise ValueError(
            f"cannot convert thin multipole {name!r} to a {length * 1e3:g} mm "
            f"thick element: not enough adjacent drift length")

    if previous is not None:
        previous['params']['l'] = max(0.0, previous_available - take_previous)
    if following is not None:
        following['params']['l'] = max(0.0, next_available - take_next)


def _convert_thin_multipoles(occurrences, length):
    """Replace OPA thin multipoles with short thick elements (scheme B)."""
    # First make no-op multipoles transparent, so they do not block the
    # adjacent-drift search of a real multipole.
    for occurrence in occurrences:
        if occurrence['type'] == 'multipole':
            order = int(round(_number_param(occurrence['params'], 'n', 0.0)))
            if order == 0:
                occurrence['type'] = 'marker'
                occurrence['params'] = {}

    for index, occurrence in enumerate(occurrences):
        kind = occurrence['type']
        params = occurrence['params']

        if kind == 'sextupole' and _number_param(params, 'l', 0.0) == 0.0:
            # OPA documents that a zero-length sextupole has an integrated
            # strength K = b3 * L.  Treat it exactly like ``multipole, n = 3``.
            order = 3
            integrated_strength = _number_param(params, 'k', 0.0)
        elif kind == 'multipole':
            if 'n' not in params:
                raise ValueError(f"OPA multipole {occurrence['name']!r} has no 'n' parameter")
            order = int(round(_number_param(params, 'n', 0.0)))
            integrated_strength = _number_param(params, 'k', 0.0)
        else:
            continue

        if order == 0:
            occurrence['type'] = 'marker'
            occurrence['params'] = {}
            continue
        if order not in (1, 2, 3, 4):
            raise NotImplementedError(
                f"OPA multipole order n={order} of element {occurrence['name']!r} "
                "is not supported; supported orders are 1, 2, 3 and 4")

        _absorb_length(occurrences, index, length, occurrence['name'])
        ax = _aperture_m(params, 'ax')
        ay = _aperture_m(params, 'ay')
        name = occurrence['name']

        if order == 1:
            element = HBend(name, length=length, theta=integrated_strength,
                            n_slices=1, Ax=ax, Ay=ay)
        elif order == 2:
            element = Quadrupole(name, length=length, k1=integrated_strength / length,
                                 n_slices=1, Ax=ax, Ay=ay)
        elif order == 3:
            element = Sextupole(name, length=length, k2=2.0 * integrated_strength / length,
                                n_slices=1, Ax=ax, Ay=ay)
        else:
            element = Octupole(name, length=length, k3=6.0 * integrated_strength / length,
                               n_slices=1, Ax=ax, Ay=ay)

        occurrence['type'] = 'element'
        occurrence['params'] = {}
        occurrence['element'] = element


def _build_element(occurrence):
    """Build a library element from an OPA occurrence."""
    if 'element' in occurrence:
        return occurrence['element']

    kind = occurrence['type']
    name = occurrence['name']
    params = occurrence['params']
    length = _number_param(params, 'l', 0.0)
    ax = _aperture_m(params, 'ax')
    ay = _aperture_m(params, 'ay')

    if kind in ('drift', 'driftspace'):
        return Drift(name, length, ax, ay)

    if kind in ('quadrupole', 'quad'):
        return Quadrupole(name, length=length, k1=_number_param(params, 'k', 0.0),
                          n_slices=_n_slices(params, 10), Ax=ax, Ay=ay)

    if kind in ('bending', 'bend', 'sbend', 'rbend'):
        if length == 0.0:
            raise NotImplementedError(
                f"zero-length OPA bending element {name!r} is not supported; "
                "represent it as a non-zero-length bending magnet")
        return HBend(
            name,
            length=length,
            theta=math.radians(_number_param(params, 't', 0.0)),
            theta_in=math.radians(_number_param(params, 't1', 0.0)),
            theta_out=math.radians(_number_param(params, 't2', 0.0)),
            k1=_number_param(params, 'k', 0.0),
            gap=_number_param(params, 'gap', 0.0),
            n_slices=_n_slices(params, 10),
            Ax=ax,
            Ay=ay,
        )

    if kind in ('sextupole', 'sext'):
        if length == 0.0:
            raise NotImplementedError(
                f"zero-length OPA sextupole {name!r} was not converted; "
                "this should have been handled by the thin-multipole pass")
        return Sextupole(
            name,
            length=length,
            k2=2.0 * _number_param(params, 'k', 0.0),
            n_slices=_n_slices(params, 4),
            Ax=ax,
            Ay=ay,
        )

    if kind in ('combined',):
        if length == 0.0:
            raise NotImplementedError(
                f"zero-length OPA combined-function element {name!r} is not supported")
        return HBend(
            name,
            length=length,
            theta=math.radians(_number_param(params, 't', 0.0)),
            theta_in=math.radians(_number_param(params, 't1', 0.0)),
            theta_out=math.radians(_number_param(params, 't2', 0.0)),
            k1=_number_param(params, 'k', 0.0),
            k2=2.0 * _number_param(params, 'm', 0.0),
            gap=_number_param(params, 'gap', 0.0),
            n_slices=_n_slices(params, 10),
            Ax=ax,
            Ay=ay,
        )

    if kind in _ZERO_LENGTH_TYPES:
        return Mark(name)

    raise NotImplementedError(
        f"OPA element type {kind!r} of element {name!r} is not supported")


def read_opa_file(filename, *, segment=None, small_length=THIN_MULTIPOLE_LENGTH,
                  set_energy=True, name=None):
    """Read an OPA ``.opa`` lattice file and return a :class:`CSLattice`.

    Thin OPA multipoles are represented by short thick elements.  The short
    length is borrowed from the adjacent drift(s), so the returned lattice
    never contains a negative-length drift.  The default short length is
    fixed to 1 mm (``THIN_MULTIPOLE_LENGTH``).  If the adjacent drift is
    shorter than this length, a ``ValueError`` is raised; pass a smaller
    ``small_length`` for tightly packed OPA lattices.

    Parameters
    ----------
    filename : str or pathlib.Path
        OPA file name.  If the file does not exist and has no ``.opa``
        suffix, ``filename + '.opa'`` is tried as well.
    segment : str, optional
        Segment to expand.  Defaults to ``'ring'`` when present, otherwise the
        last segment defined in the file.
    small_length : float, optional
        Length in metres of the short thick element replacing a thin
        multipole.  Defaults to 1 mm.
    set_energy : bool, optional
        If true (default), update the global reference energy from the OPA
        ``energy`` line.  OPA energies are in GeV; the library uses MeV.
    name : str, optional
        Lattice name.  Defaults to the file stem.

    Returns
    -------
    CSLattice
    """
    path = Path(filename)
    if not path.is_file():
        alternative = Path(str(path) + '.opa')
        if alternative.is_file():
            path = alternative
        else:
            raise FileNotFoundError(f'OPA file not found: {filename}')

    if small_length <= 0.0:
        raise ValueError('small_length must be positive')

    text = path.read_text(encoding='utf-8')
    element_defs, segment_defs, energy = _parse_opa_text(text)

    if not element_defs:
        raise ValueError(f'no elements found in OPA file {path}')
    if not segment_defs:
        raise ValueError(f'no segments found in OPA file {path}')

    if set_energy and energy is not None:
        set_ref_energy(energy * 1000.0)

    sequence_name, n_periods = _select_segment(segment_defs, segment)
    names = _expand_segment(sequence_name, element_defs, segment_defs)
    occurrences = _make_occurrences(names, element_defs)
    _convert_thin_multipoles(occurrences, small_length)
    elements = [_build_element(occurrence) for occurrence in occurrences]

    lattice_name = path.stem if name is None else name
    return CSLattice(elements, n_periods=n_periods, name=lattice_name)
