"""Native simplestoragering lattice data format (``.slr``).

The safe format is a single Python literal data structure.  It is read with
``ast.literal_eval`` and therefore never executes arbitrary Python code.
Trusted Python lattice builders are simply loaded with the normal Python
import mechanism.
"""
import ast
import math
import pprint
from pathlib import Path

from ..CSLattice import CSLattice
from ..Drift import Drift
from ..HBend import HBend
from ..Octupole import Octupole
from ..Quadrupole import Quadrupole
from ..RFCavity import RFCavity
from ..Sextupole import Sextupole
from ..components import LineEnd, Mark
from ..globalvars import refEnergy, set_ref_energy


FORMAT_NAME = "simplestoragering-lattice"
FORMAT_VERSION = 1
DEFAULT_EXTENSION = ".slr"

_MAX_ELEMENTS = 1_000_000
_MAX_PERIODS = 1_000_000

_TOP_LEVEL_KEYS = {
    "format", "version", "name", "energy_MeV", "n_periods",
    "elements", "sequence", "description",
}

_COMMON_ELEMENT_KEYS = {"type", "name"}
_MAGNET_KEYS = {"length", "Ax", "Ay", "n_slices", "A", "B"}

_ELEMENT_KEYS = {
    "Drift": {"length", "Ax", "Ay"},
    "Quadrupole": _MAGNET_KEYS | {
        "k1", "k2", "k3",
        "FringeQuadEntrance", "FringeQuadExit", "fringeIntM0", "fringeIntP0",
    },
    "HBend": _MAGNET_KEYS | {
        "theta", "theta_deg", "theta_in", "theta_in_deg",
        "theta_out", "theta_out_deg", "k1", "k2", "k3",
        "gap", "fint_in", "fint_out", "edge_method",
        "FringeQuadEntrance", "FringeQuadExit",
        "fringeIntM0", "fringeIntP0",
        "FringeBendEntrance", "FringeBendExit",
    },
    "Sextupole": _MAGNET_KEYS | {"k2", "k3"},
    "Octupole": _MAGNET_KEYS | {"k3"},
    "RFCavity": {
        "voltage_MeV", "voltage", "frequency_Hz", "frequency",
        "harmonic_number", "phase", "enable",
    },
    "Mark": set(),
}


def _resolve_read_path(filename, suffix):
    path = Path(filename)
    if path.is_file():
        return path
    alternative = Path(str(path) + suffix)
    if alternative.is_file():
        return alternative
    raise FileNotFoundError(f'lattice file not found: {filename}')


def _resolve_write_path(filename, suffix):
    path = Path(filename)
    if not path.suffix:
        path = Path(str(path) + suffix)
    return path


def _finite_float(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{where} must be a number')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{where} must be finite')
    return value


def _as_float(spec, key, default=None):
    if key not in spec:
        if default is None:
            raise ValueError(f'missing required parameter {key!r}')
        return float(default)
    return _finite_float(spec[key], key)


def _as_int(spec, key, default=None):
    if key not in spec:
        if default is None:
            raise ValueError(f'missing required parameter {key!r}')
        return int(default)
    value = spec[key]
    if isinstance(value, bool):
        raise ValueError(f'{key} must be an integer')
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f'{key} must be an integer')
        value = int(value)
    if not isinstance(value, int):
        raise ValueError(f'{key} must be an integer')
    return value


def _as_str(value, where):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{where} must be a non-empty string')
    return value


def _as_list(value, where):
    if not isinstance(value, (list, tuple)):
        raise ValueError(f'{where} must be a list')
    return list(value)


def _as_float_list(value, where):
    values = _as_list(value, where)
    return [_finite_float(item, where) for item in values]


def _as_fringe_integrals(spec, key):
    if key not in spec:
        return None
    value = spec[key]
    if value is None:
        return None
    values = _as_float_list(value, key)
    if len(values) != 5:
        raise ValueError(f'{key} must contain exactly 5 numbers')
    return values


def _as_optional_int(spec, key):
    if key not in spec or spec[key] is None:
        return None
    return _as_int(spec, key)


def _angle_rad(spec, base):
    rad_key = base
    deg_key = base + '_deg'
    if rad_key in spec and deg_key in spec:
        raise ValueError(f'specify only one of {rad_key!r} and {deg_key!r}')
    if deg_key in spec:
        return math.radians(_finite_float(spec[deg_key], deg_key))
    if rad_key in spec:
        return _finite_float(spec[rad_key], rad_key)
    return 0.0


def _validate_aperture(spec, key):
    if key not in spec:
        return 10.0
    value = _finite_float(spec[key], key)
    if value <= 0.0:
        raise ValueError(f'{key} must be positive')
    return value


def _validate_length(spec):
    length = _as_float(spec, 'length', 0.0)
    if length < 0.0:
        raise ValueError('length must be non-negative')
    return length


def _validate_n_slices(spec, default):
    value = _as_int(spec, 'n_slices', default)
    if value < 1:
        raise ValueError('n_slices must be at least 1')
    return value


def _apply_multipole_arrays(element, spec, name):
    for key in ('A', 'B'):
        if key not in spec:
            continue
        values = _as_float_list(spec[key], f'{name}.{key}')
        try:
            setattr(element, key, values)
        except (AttributeError, ValueError) as exc:
            raise ValueError(f'cannot set {key} coefficients of element {name!r}: {exc}') from exc


def _build_element(name, spec):
    if not isinstance(spec, dict):
        raise ValueError(f'element {name!r} must be a dictionary')
    kind = spec.get('type')
    if not isinstance(kind, str) or kind not in _ELEMENT_KEYS:
        raise ValueError(f'element {name!r} has unsupported or missing type {kind!r}')

    unknown = set(spec) - _ELEMENT_KEYS[kind] - _COMMON_ELEMENT_KEYS
    if unknown:
        raise ValueError(
            f'element {name!r} of type {kind!r} has unknown parameters: '
            f'{", ".join(sorted(unknown))}')

    element_name = _as_str(spec.get('name', name), f'{name}.name')
    if kind == 'Mark':
        return Mark(element_name)

    length = _validate_length(spec)
    ax = _validate_aperture(spec, 'Ax')
    ay = _validate_aperture(spec, 'Ay')

    if kind == 'Drift':
        return Drift(element_name, length=length, Ax=ax, Ay=ay)

    if kind == 'Quadrupole':
        kwargs = dict(
            length=length,
            k1=_as_float(spec, 'k1', 0.0),
            k2=_as_float(spec, 'k2', 0.0),
            k3=_as_float(spec, 'k3', 0.0),
            n_slices=_validate_n_slices(spec, 10),
            Ax=ax,
            Ay=ay,
        )
        for key in ('FringeQuadEntrance', 'FringeQuadExit'):
            if key in spec:
                kwargs[key] = _as_int(spec, key)
        for key in ('fringeIntM0', 'fringeIntP0'):
            if key in spec:
                kwargs[key] = _as_fringe_integrals(spec, key)
        element = Quadrupole(element_name, **kwargs)
        _apply_multipole_arrays(element, spec, name)
        return element

    if kind == 'HBend':
        if length == 0.0:
            raise ValueError(
                f'HBend {name!r} cannot have zero length; use a non-zero length')
        kwargs = dict(
            length=length,
            theta=_angle_rad(spec, 'theta'),
            theta_in=_angle_rad(spec, 'theta_in'),
            theta_out=_angle_rad(spec, 'theta_out'),
            k1=_as_float(spec, 'k1', 0.0),
            k2=_as_float(spec, 'k2', 0.0),
            k3=_as_float(spec, 'k3', 0.0),
            gap=_as_float(spec, 'gap', 0.0),
            fint_in=_as_float(spec, 'fint_in', 0.5),
            fint_out=_as_float(spec, 'fint_out', 0.5),
            n_slices=_validate_n_slices(spec, 10),
            Ax=ax,
            Ay=ay,
        )
        if 'edge_method' in spec:
            kwargs['edge_method'] = _as_int(spec, 'edge_method')
        for key in ('FringeQuadEntrance', 'FringeQuadExit',
                    'FringeBendEntrance', 'FringeBendExit'):
            if key in spec:
                kwargs[key] = _as_optional_int(spec, key)
        for key in ('fringeIntM0', 'fringeIntP0'):
            if key in spec:
                kwargs[key] = _as_fringe_integrals(spec, key)
        element = HBend(element_name, **kwargs)
        _apply_multipole_arrays(element, spec, name)
        return element

    if kind == 'Sextupole':
        element = Sextupole(
            element_name,
            length=length,
            k2=_as_float(spec, 'k2', 0.0),
            k3=_as_float(spec, 'k3', 0.0),
            n_slices=_validate_n_slices(spec, 4),
            Ax=ax,
            Ay=ay,
        )
        _apply_multipole_arrays(element, spec, name)
        return element

    if kind == 'Octupole':
        element = Octupole(
            element_name,
            length=length,
            k3=_as_float(spec, 'k3', 0.0),
            n_slices=_validate_n_slices(spec, 1),
            Ax=ax,
            Ay=ay,
        )
        _apply_multipole_arrays(element, spec, name)
        return element

    if kind == 'RFCavity':
        voltage = spec.get('voltage_MeV', spec.get('voltage', 0.0))
        frequency = spec.get('frequency_Hz', spec.get('frequency', 0.0))
        voltage = _finite_float(voltage, f'{name}.voltage_MeV')
        frequency = _finite_float(frequency, f'{name}.frequency_Hz')
        if voltage < 0.0:
            raise ValueError(f'{name}.voltage_MeV must be non-negative')
        if frequency <= 0.0:
            raise ValueError(f'{name}.frequency_Hz must be positive')
        harmonic_number = _as_int(spec, 'harmonic_number', 0)
        if harmonic_number < 0:
            raise ValueError(f'{name}.harmonic_number must be non-negative')
        element = RFCavity(
            element_name,
            voltage_in_MeV=voltage,
            frequency=frequency,
            harmonic_number=harmonic_number,
            phase=_as_float(spec, 'phase', 0.0),
        )
        if 'enable' in spec:
            element.enable = _as_int(spec, 'enable')
        return element

    raise AssertionError('unreachable')


def _validate_lattice_data(data):
    if not isinstance(data, dict):
        raise ValueError('the .slr file must contain a single dictionary')

    unknown = set(data) - _TOP_LEVEL_KEYS
    if unknown:
        raise ValueError(f'unknown top-level keys: {", ".join(sorted(unknown))}')
    for key in ('format', 'version', 'elements', 'sequence'):
        if key not in data:
            raise ValueError(f'missing required top-level key {key!r}')

    if data['format'] != FORMAT_NAME:
        raise ValueError(
            f"unsupported lattice format {data['format']!r}; "
            f"expected {FORMAT_NAME!r}")
    version = _as_int(data, 'version')
    if version != FORMAT_VERSION:
        raise ValueError(
            f'unsupported lattice format version {version}; '
            f'this reader supports version {FORMAT_VERSION}')

    elements = data['elements']
    if not isinstance(elements, dict) or not elements:
        raise ValueError('elements must be a non-empty dictionary')
    if len(elements) > _MAX_ELEMENTS:
        raise ValueError('too many element definitions')

    sequence = data['sequence']
    if not isinstance(sequence, list) or not sequence:
        raise ValueError('sequence must be a non-empty list')
    if len(sequence) > _MAX_ELEMENTS:
        raise ValueError('sequence is too long')

    element_names = set()
    for name, spec in elements.items():
        _as_str(name, 'element name')
        if name.startswith('__'):
            raise ValueError(f'illegal element name {name!r}')
        if not isinstance(spec, dict):
            raise ValueError(f'element {name!r} must be a dictionary')
        kind = spec.get('type')
        if not isinstance(kind, str) or kind not in _ELEMENT_KEYS:
            raise ValueError(f'element {name!r} has unsupported or missing type {kind!r}')
        unknown = set(spec) - _ELEMENT_KEYS[kind] - _COMMON_ELEMENT_KEYS
        if unknown:
            raise ValueError(
                f'element {name!r} of type {kind!r} has unknown parameters: '
                f'{", ".join(sorted(unknown))}')
        if 'name' in spec:
            _as_str(spec['name'], f'{name}.name')
        element_names.add(name)

    for item in sequence:
        _as_str(item, 'sequence entry')
        if item not in element_names:
            raise ValueError(f'sequence references unknown element {item!r}')

    if 'n_periods' in data:
        n_periods = _as_int(data, 'n_periods')
        if n_periods < 1 or n_periods > _MAX_PERIODS:
            raise ValueError('n_periods must be a positive integer within range')

    if 'energy_MeV' in data:
        energy = _finite_float(data['energy_MeV'], 'energy_MeV')
        if energy <= 0.0:
            raise ValueError('energy_MeV must be positive')

    if 'name' in data:
        _as_str(data['name'], 'name')
    if 'description' in data and not isinstance(data['description'], str):
        raise ValueError('description must be a string')


def _optional_fringe_arrays(element):
    result = {}
    for key in ('fringeIntM0', 'fringeIntP0'):
        values = getattr(element, key, None)
        if values is not None:
            result[key] = [float(value) for value in values]
    return result


def _optional_fringe_flags(element):
    result = {}
    for key in ('FringeQuadEntrance', 'FringeQuadExit',
                'FringeBendEntrance', 'FringeBendExit'):
        value = getattr(element, key, None)
        if value is not None:
            result[key] = int(value)
    return result


def _optional_multipole_arrays(element):
    """Return A/B only when they differ from the standard k1/k2/k3 terms."""
    array_a = getattr(element, 'A', None)
    array_b = getattr(element, 'B', None)
    if array_a is None or array_b is None:
        return {}
    values_a = [float(value) for value in array_a]
    values_b = [float(value) for value in array_b]
    standard = [0.0] * len(values_b)
    if len(standard) > 1:
        standard[1] = float(getattr(element, 'k1', 0.0))
    if len(standard) > 2:
        standard[2] = float(getattr(element, 'k2', 0.0)) / 2.0
    if len(standard) > 3:
        standard[3] = float(getattr(element, 'k3', 0.0)) / 6.0
    if (any(abs(value) > 1e-15 for value in values_a)
            or any(abs(values_b[i] - standard[i]) > 1e-15
                   for i in range(min(len(values_b), len(standard))))):
        return {'A': values_a, 'B': values_b}
    return {}


def _element_to_spec(element):
    if isinstance(element, LineEnd):
        return None
    if isinstance(element, Mark):
        return {'type': 'Mark'}
    if isinstance(element, Drift):
        return {
            'type': 'Drift',
            'length': float(element.length),
            'Ax': float(element.Ax),
            'Ay': float(element.Ay),
        }
    if isinstance(element, Quadrupole):
        spec = {
            'type': 'Quadrupole',
            'length': float(element.length),
            'k1': float(element.k1),
            'k2': float(element.k2),
            'k3': float(element.k3),
            'n_slices': int(element.n_slices),
            'Ax': float(element.Ax),
            'Ay': float(element.Ay),
        }
        spec.update(_optional_fringe_flags(element))
        spec.update(_optional_fringe_arrays(element))
        spec.update(_optional_multipole_arrays(element))
        return spec
    if isinstance(element, HBend):
        spec = {
            'type': 'HBend',
            'length': float(element.length),
            'theta_deg': math.degrees(float(element.theta)),
            'theta_in_deg': math.degrees(float(element.theta_in)),
            'theta_out_deg': math.degrees(float(element.theta_out)),
            'k1': float(element.k1),
            'k2': float(element.k2),
            'k3': float(element.k3),
            'gap': float(element.gap),
            'fint_in': float(element.fint_in),
            'fint_out': float(element.fint_out),
            'n_slices': int(element.n_slices),
            'Ax': float(element.Ax),
            'Ay': float(element.Ay),
        }
        edge_method = getattr(element, 'edge_method', None)
        if edge_method is not None:
            spec['edge_method'] = int(edge_method)
        spec.update(_optional_fringe_flags(element))
        spec.update(_optional_fringe_arrays(element))
        spec.update(_optional_multipole_arrays(element))
        return spec
    if isinstance(element, Sextupole):
        spec = {
            'type': 'Sextupole',
            'length': float(element.length),
            'k2': float(element.k2),
            'k3': float(element.k3),
            'n_slices': int(element.n_slices),
            'Ax': float(element.Ax),
            'Ay': float(element.Ay),
        }
        spec.update(_optional_multipole_arrays(element))
        return spec
    if isinstance(element, Octupole):
        spec = {
            'type': 'Octupole',
            'length': float(element.length),
            'k3': float(element.k3),
            'n_slices': int(element.n_slices),
            'Ax': float(element.Ax),
            'Ay': float(element.Ay),
        }
        spec.update(_optional_multipole_arrays(element))
        return spec
    if isinstance(element, RFCavity):
        return {
            'type': 'RFCavity',
            'voltage_MeV': float(element.voltage),
            'frequency_Hz': float(element.f_rf),
            'harmonic_number': int(element.harmonic_number),
            'phase': float(element.phase),
            'enable': int(element.enable),
        }
    raise TypeError(f'cannot serialize element type {type(element).__name__}')


def write_lattice_file(lattice, filename=None):
    """Write a lattice to the safe native ``.slr`` data format.

    The resulting file is a Python literal dictionary and contains no
    executable code.  If ``filename`` has no suffix, ``.slr`` is appended.
    """
    if not isinstance(lattice, CSLattice):
        raise TypeError('lattice must be a CSLattice')

    if filename is None:
        path = Path(f'{lattice.name}{DEFAULT_EXTENSION}')
    else:
        path = _resolve_write_path(filename, DEFAULT_EXTENSION)

    elements = {}
    sequence = []
    all_original_names = {
        _as_str(element.name, 'element name')
        for element in lattice.elements
        if not isinstance(element, LineEnd)
    }
    definitions = {}

    for element in lattice.elements:
        spec = _element_to_spec(element)
        if spec is None:
            continue
        original_name = _as_str(element.name, 'element name')
        candidates = definitions.setdefault(original_name, [])

        key = None
        for previous_spec, previous_key in candidates:
            if previous_spec == spec:
                key = previous_key
                break

        if key is None:
            if not candidates:
                key = original_name
            else:
                suffix = 2
                while True:
                    candidate = f'{original_name}__{suffix}'
                    if candidate not in elements and candidate not in all_original_names:
                        key = candidate
                        break
                    suffix += 1
            stored_spec = spec
            if key != original_name:
                stored_spec = dict(spec)
                stored_spec['name'] = original_name
            elements[key] = stored_spec
            candidates.append((spec, key))

        sequence.append(key)

    data = {
        'format': FORMAT_NAME,
        'version': FORMAT_VERSION,
        'name': str(lattice.name),
        'energy_MeV': float(refEnergy()),
        'n_periods': int(lattice.n_periods),
        'elements': elements,
        'sequence': sequence,
    }

    text = ('# simplestoragering lattice data; safe literal format\n'
            + pprint.pformat(data, width=100, sort_dicts=False)
            + '\n')
    path.write_text(text, encoding='utf-8')
    return path


def read_lattice_file(filename, *, set_energy=True, name=None):
    """Read a safe native ``.slr`` lattice file and return a ``CSLattice``.

    Arbitrary Python code is never executed.  The file must contain a single
    literal dictionary using the ``simplestoragering-lattice`` format.
    If ``filename`` does not exist and has no suffix, ``.slr`` is tried.
    """
    path = _resolve_read_path(filename, DEFAULT_EXTENSION)
    text = path.read_text(encoding='utf-8')

    try:
        data = ast.literal_eval(text.strip())
    except (SyntaxError, ValueError) as exc:
        raise ValueError(
            f'{path} is not a valid safe lattice file; only literal data is '
            'allowed (arbitrary Python code is rejected)') from exc

    _validate_lattice_data(data)

    if set_energy and 'energy_MeV' in data:
        set_ref_energy(_finite_float(data['energy_MeV'], 'energy_MeV'))

    n_periods = _as_int(data, 'n_periods', 1) if 'n_periods' in data else 1
    if n_periods < 1:
        raise ValueError('n_periods must be positive')

    cache = {}
    elements = []
    for element_name in data['sequence']:
        if element_name not in cache:
            cache[element_name] = _build_element(
                element_name, data['elements'][element_name])
        elements.append(cache[element_name])

    lattice_name = path.stem if name is None else _as_str(name, 'name')
    return CSLattice(elements, n_periods=n_periods, name=lattice_name)
