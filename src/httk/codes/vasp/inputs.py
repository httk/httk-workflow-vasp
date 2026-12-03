"""POSCAR/INCAR/KPOINTS/POTCAR preparation and provenance helpers.

This is the input-side of the dependency-free VASP interface: reading and
rewriting the four VASP input files, assembling a POTCAR with recorded
provenance, and the :func:`prepare_vasp_inputs` entry point that ties them
together. Historical authorship is documented in *httk-workflow*'s
``httk/workflow/compat/v1/v1_runtime/NOTICE``.
"""

import bz2
import gzip
import hashlib
import logging
import lzma
import math
import os
import random
import re
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from httk.core.digests import sha256_file
from httk.workflow.codes import utc_now, write_json_atomic

_LOGGER = logging.getLogger(__name__)

#: The k-point centering every entry point starts from. Monkhorst-Pack is the
#: starting point rather than Gamma because the reviewed remedy ladder promotes
#: ``("centering", "Gamma")`` as the *fix* for the ``kpoints_class`` and
#: ``kpoint_shifts`` failure classes: a workflow that already starts at Gamma has
#: no such remedy left to apply.
DEFAULT_KPOINT_CENTERING = "Monkhorst-Pack"
KPOINT_CENTERINGS = ("Gamma", "Monkhorst-Pack")


@dataclass(frozen=True)
class PoscarHeader:
    """The VASP-5 header information needed by execution helpers.

    :param comment: Preserve the POSCAR comment line.
    :param scale: Preserve the universal POSCAR scale.
    :param lattice: Preserve the three lattice vectors.
    :param species: Preserve the VASP-5 species names.
    :param counts: Preserve the atom count for each species.
    """

    comment: str
    scale: float
    lattice: tuple[tuple[float, float, float], ...]
    species: tuple[str, ...]
    counts: tuple[int, ...]


def read_poscar_header(path: str | os.PathLike[str] = "POSCAR") -> PoscarHeader:
    """Read a VASP-5 POSCAR header without interpreting site coordinates.

    :param path: Read the POSCAR file at this path.
    :return: The parsed POSCAR header.
    :raises ValueError: If the header is too short or malformed.
    """

    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if len(lines) < 7:
        raise ValueError("POSCAR has fewer than seven header lines")
    try:
        scale = float(lines[1].split()[0])
        raw_lattice = [tuple(float(item) for item in lines[index].split()) for index in range(2, 5)]
        counts = tuple(int(item) for item in lines[6].split())
    except (IndexError, ValueError) as exc:
        raise ValueError("POSCAR contains an invalid scale, lattice, or count line") from exc
    if len(raw_lattice) != 3 or any(len(row) != 3 for row in raw_lattice):
        raise ValueError("POSCAR lattice must contain three three-component rows")
    lattice = (
        (raw_lattice[0][0], raw_lattice[0][1], raw_lattice[0][2]),
        (raw_lattice[1][0], raw_lattice[1][1], raw_lattice[1][2]),
        (raw_lattice[2][0], raw_lattice[2][1], raw_lattice[2][2]),
    )
    species = tuple(lines[5].split())
    if not species or len(species) != len(counts) or any(value < 0 for value in counts):
        raise ValueError("POSCAR requires matching VASP-5 species and nonnegative counts")
    return PoscarHeader(lines[0], scale, lattice, species, counts)


def _magmom_override(header: PoscarHeader) -> str | None:
    """Return the ``[MAGMOM=...]`` override in the POSCAR comment, or ``None`` without one."""

    override = re.search(r"\[MAGMOM=([^\]]+)\]", header.comment)
    return None if override is None else override.group(1)


def suggested_magnetic_moments(path: str | os.PathLike[str] = "POSCAR") -> str:
    """Return the POSCAR comment's ``MAGMOM`` override, else VASP's default of one Bohr magneton per ion.

    Without an override this is the ``MAGMOM`` VASP assumes for ``ISPIN = 2``
    when the INCAR sets none, written per species as ``count*1``. *httk* v1's
    five-per-atom starting guess is gone: a high-spin start is an explicit
    ``MAGMOM`` in ``incar_tags`` or a per-structure ``[MAGMOM=...]`` in the
    POSCAR comment.

    :param path: Read the POSCAR comment and species counts from this path.
    :return: The override or VASP's default MAGMOM value.
    """

    header = read_poscar_header(path)
    override = _magmom_override(header)
    return override if override is not None else " ".join(f"{count}*1" for count in header.counts)


def _cross(left: Sequence[float], right: Sequence[float]) -> tuple[float, float, float]:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def automatic_kpoint_grid(
    density: float,
    *,
    poscar: str | os.PathLike[str] = "POSCAR",
    minimum: int = 3,
    equal: bool = False,
    bump: int = 0,
) -> tuple[int, int, int]:
    """Calculate a reciprocal-length automatic grid.

    :param density: Scale reciprocal lengths by this positive density.
    :param poscar: Read lattice vectors from this POSCAR.
    :param minimum: Enforce this minimum value in each grid direction.
    :param equal: Use the largest direction value for all directions.
    :param bump: Add this nonnegative amount to each calculated direction.
    :return: The three automatic grid dimensions.
    :raises ValueError: If an argument is invalid or the lattice is singular.
    """

    if density <= 0 or minimum < 1 or bump < 0:
        raise ValueError("density must be positive; minimum must be positive; bump cannot be negative")
    lengths = _reciprocal_lengths(read_poscar_header(poscar))
    values = tuple(max(minimum, math.ceil(density * length + 0.5) + bump) for length in lengths)
    grid = (values[0], values[1], values[2])
    if equal:
        largest = max(grid)
        return largest, largest, largest
    return grid


def _reciprocal_lengths(header: PoscarHeader) -> tuple[float, float, float]:
    """Return the reciprocal lattice vector lengths of a POSCAR header in 1/Å, without the factor 2π."""

    first, second, third = header.lattice
    determinant = _dot(first, _cross(second, third))
    if abs(determinant) < 1e-12:
        raise ValueError("POSCAR lattice is singular")
    scale = header.scale
    if scale < 0:
        scale = (-scale / abs(determinant)) ** (1.0 / 3.0)
    if scale == 0:
        raise ValueError("POSCAR scale cannot be zero")
    reciprocal = (
        _cross(second, third),
        _cross(third, first),
        _cross(first, second),
    )
    first_length, second_length, third_length = (
        math.sqrt(_dot(row, row)) / abs(determinant * scale) for row in reciprocal
    )
    return first_length, second_length, third_length


def write_automatic_kpoints(
    grid: Sequence[int],
    path: str | os.PathLike[str] = "KPOINTS",
    *,
    centering: str = DEFAULT_KPOINT_CENTERING,
) -> Path:
    """Write a standard automatic KPOINTS file.

    The centering defaults to :data:`DEFAULT_KPOINT_CENTERING` here, in
    :class:`~httk.codes.vasp.inputs.VaspPreparationOptions`, and in the Bash bridge, so a workflow that
    hits a k-point failure class still has the ``Gamma`` remedy available.

    :param grid: Write these three positive grid dimensions.
    :param path: Write the KPOINTS file to this path.
    :param centering: Use this supported k-point centering.
    :return: The written KPOINTS path.
    :raises ValueError: If the grid or centering is unsupported.
    """

    values = tuple(grid)
    if len(values) != 3 or any(isinstance(value, bool) or value < 1 for value in values):
        raise ValueError("grid must contain three positive integers")
    if centering not in KPOINT_CENTERINGS:
        raise ValueError("centering must be 'Gamma' or 'Monkhorst-Pack'")
    destination = Path(path)
    destination.write_text(
        f"Automatic mesh generated by httk\n0\n{centering}\n{values[0]} {values[1]} {values[2]}\n0 0 0\n",
        encoding="utf-8",
    )
    return destination


def read_incar(path: str | os.PathLike[str] = "INCAR") -> dict[str, str]:
    """Read the last value of each simple INCAR assignment.

    :param path: Read the INCAR file at this path.
    :return: Upper-case INCAR tags mapped to their last values.
    """

    result: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        content = re.split(r"[#!]", line, maxsplit=1)[0]
        for statement in content.split(";"):
            name, separator, value = statement.partition("=")
            key = name.strip().upper()
            if separator and key:
                result[key] = value.strip()
    return result


def _true(value: str | None) -> bool:
    """Return whether an INCAR value is a true Fortran logical (``.TRUE.``, ``T``, ...)."""

    return value is not None and value.strip().lstrip(".")[:1].upper() == "T"


def _incar_statement_tag(statement: str) -> str | None:
    """Return the tag one ``NAME = VALUE`` statement assigns, if it assigns one."""

    name, separator, _ = statement.partition("=")
    key = name.strip().upper()
    return key if separator and key else None


def update_incar(
    values: Mapping[str, object],
    path: str | os.PathLike[str] = "INCAR",
) -> Path:
    """Atomically replace or remove selected INCAR tags while preserving other lines.

    VASP allows several ``;``-separated assignments per line, and
    :func:`read_incar` reads them all, so an update has to rewrite the individual
    statements of a line rather than drop or keep the whole line: updating
    ``ISYM`` in ``ISPIN = 2 ; ISYM = 2`` leaves ``ISPIN = 2`` and appends the new
    ``ISYM``, instead of leaving a line that still assigns the old value. A value
    of ``None`` removes every assignment of its tag and writes none, which leaves
    the tag at VASP's own default; this holds for every caller, including a remedy
    policy's ``incar.<TAG>`` change. A line left without statements or comment
    disappears, and so does the launch wrapper's ``# httk: rounded from ...``
    marker of a replaced line, since it described the old value. The file keeps its mode, its line endings (CRLF stays CRLF) and a
    missing final newline.

    :param values: Replace these INCAR tag assignments; a ``None`` value removes the tag.
    :param path: Update the INCAR file at this path.
    :return: The updated INCAR path.
    :raises ValueError: If a tag name is empty or invalid.
    """

    destination = Path(path)
    _write_text_atomic(destination, _updated_incar(destination.read_text(encoding="utf-8"), values))
    return destination


def _updated_incar(text: str, values: Mapping[str, object]) -> str:
    """Return INCAR ``text`` with the tags of ``values`` replaced (removed for ``None``), as in :func:`update_incar`."""

    normalized = {str(name).strip().upper(): None if value is None else str(value) for name, value in values.items()}
    if not normalized or any(not name or re.fullmatch(r"[A-Z][A-Z0-9_]*", name) is None for name in normalized):
        raise ValueError("INCAR updates require valid nonempty tag names")
    kept: list[str] = []
    for line in text.splitlines():
        comment_match = re.search(r"[#!]", line)
        content = line if comment_match is None else line[: comment_match.start()]
        comment = "" if comment_match is None else line[comment_match.start() :]
        statements = content.split(";")
        if not any(_incar_statement_tag(item) in normalized for item in statements):
            # Nothing on this line is replaced, so it survives byte for byte.
            kept.append(line)
            continue
        surviving = [item.strip() for item in statements if _incar_statement_tag(item) not in normalized]
        remainder = " ; ".join(item for item in surviving if item)
        if re.match(r"#[ \t]*httk: rounded from", comment):
            # The launch wrapper's NBANDS marker describes the value replaced here, so it goes with it.
            comment = ""
        if remainder and comment:
            kept.append(f"{remainder} {comment}")
        elif remainder or comment:
            kept.append(remainder or comment)
    # Appended in tag order: the same set of updates then always produces the same
    # file, whatever order the caller's mapping happened to have.
    kept.extend(f"{name} = {value}" for name, value in sorted(normalized.items()) if value is not None)
    return "\n".join(kept) + ("\n" if text.endswith("\n") else "")


def _read_potential(path: Path) -> bytes:
    if path.name == "POTCAR":
        return path.read_bytes()
    if path.name == "POTCAR.gz":
        return gzip.decompress(path.read_bytes())
    if path.name == "POTCAR.bz2":
        return bz2.decompress(path.read_bytes())
    if path.name in {"POTCAR.xz", "POTCAR.lzma"}:
        return lzma.decompress(path.read_bytes())
    if path.name == "POTCAR.Z":
        executable = shutil.which("gzip") or shutil.which("uncompress")
        if executable is None:
            raise RuntimeError("reading legacy POTCAR.Z requires gzip or uncompress")
        completed = subprocess.run(
            [executable, "-cd", str(path)],
            check=False,
            capture_output=True,
        )
        if completed.returncode:
            raise ValueError(f"cannot decompress {path}: {completed.stderr.decode(errors='replace').strip()}")
        return completed.stdout
    raise ValueError(f"unsupported pseudopotential compression: {path}")


@dataclass(frozen=True)
class PotcarChoice:
    """Which pseudopotential of a library one species was given.

    The suffix policy of :func:`assemble_potcar` silently prefers one PAW variant
    over another, and the choice changes the numbers a calculation produces, so
    every choice is recorded: the variant directory, the suffix that selected it,
    the full source path, its digest, and the ``TITEL`` the potential names
    itself with.

    :param species: Record the POSCAR species name.
    :param variant: Record the selected pseudopotential directory name.
    :param suffix: Record the suffix selected for the species.
    :param source: Record the source potential path.
    :param sha256: Record the source file digest.
    :param titel: Record the potential's ``TITEL`` value, when present.
    :param override: Record whether the variant was named explicitly rather than chosen by suffix.
    """

    species: str
    variant: str
    suffix: str
    source: Path
    sha256: str
    titel: str | None
    override: bool = False

    def as_mapping(self) -> dict[str, object]:
        """Serialize the potential choice.

        :return: The JSON-compatible choice mapping.
        """
        return {
            "species": self.species,
            "variant": self.variant,
            "suffix": self.suffix,
            "source": str(self.source),
            "sha256": self.sha256,
            "titel": self.titel,
            "override": self.override,
        }


@dataclass(frozen=True)
class PotcarAssembly:
    """One assembled POTCAR and the provenance of every piece in it.

    :param path: Record the assembled POTCAR path.
    :param library: Record the pseudopotential library root.
    :param choices: Record the selected potential for each species.
    :param provenance: Record the provenance output path.
    """

    path: Path
    library: Path
    choices: tuple[PotcarChoice, ...]
    provenance: Path

    def as_mapping(self) -> dict[str, object]:
        """Serialize the assembly provenance.

        :return: The JSON-compatible provenance mapping.
        """
        return {
            "format": "httk-vasp-potcar-provenance",
            "format_version": 2,
            "potcar": str(self.path),
            "library": str(self.library),
            "assembled_at": utc_now(),
            "potentials": [item.as_mapping() for item in self.choices],
        }


def parse_potcar_variants(value: object) -> dict[str, str]:
    """Parse per-species pseudopotential variant overrides.

    The overrides name the full variant directory of a species, the way VASP
    users name potentials: ``{"Hf": "Hf_pv"}``, or the space-separated string
    ``"Hf=Hf_pv Zr=Zr_sv"`` that Bash runners and workspace settings carry.
    A variant is the species itself or the species followed by ``_``, ``.`` or a
    digit (``Hf_pv``, ``H.5``, ``H1.25``).
    Species are matched as written in the POSCAR; an override for a species the
    POSCAR does not contain is unused.

    :param value: Parse this mapping, ``SPECIES=VARIANT`` string, or ``None``/``""`` for no overrides.
    :return: The validated species to variant mapping.
    :raises ValueError: If the value or one of its entries is malformed, a species
        repeats, or a variant does not belong to its species.
    """

    if value is None or value == "":
        return {}
    pairs: list[tuple[object, object]] = []
    if isinstance(value, str):
        for token in value.split():
            name, separator, directory = token.partition("=")
            if not separator:
                raise ValueError(f"potcar_variants entry {token!r} is not of the form SPECIES=VARIANT")
            pairs.append((name, directory))
    elif isinstance(value, Mapping):
        pairs.extend(value.items())
    else:
        raise ValueError(
            f"potcar_variants must be a mapping or a 'SPECIES=VARIANT ...' string, not {type(value).__name__}"
        )
    variants: dict[str, str] = {}
    for species, variant in pairs:
        if not isinstance(species, str) or not isinstance(variant, str) or not species or not variant:
            raise ValueError(f"potcar_variants entry {species!r}={variant!r} needs a nonempty species and variant")
        if species in variants:
            raise ValueError(f"potcar_variants names species {species!r} more than once")
        # ``Hf_pv``, and the fractional hydrogens ``H.5`` and ``H1.25``; never ``He`` for ``H``.
        following = variant[len(species) : len(species) + 1]
        if not variant.startswith(species) or (following and following not in "_." and not following.isdigit()):
            raise ValueError(f"potcar_variants entry {species}={variant} names a variant of another species")
        # The variant becomes a directory below the library root.
        if any(character.isspace() or character in "/\\" for character in variant):
            raise ValueError(f"potcar_variants entry {species}={variant!r} is not a plain directory name")
        variants[species] = variant
    return variants


def assemble_potcar(
    library: str | os.PathLike[str],
    *,
    poscar: str | os.PathLike[str] = "POSCAR",
    output: str | os.PathLike[str] = "POTCAR",
    suffix_preference: Iterable[str] = ("_3", "_2", "_d", "_sv", "_pv", "", "_h", "_s"),
    provenance: str | os.PathLike[str] | None = None,
    variants: Mapping[str, str] | None = None,
) -> PotcarAssembly:
    """Assemble POTCAR from explicit species and a configurable suffix policy.

    The suffix policy decides which PAW variant each species gets, so the result
    describes what it chose: the returned :class:`PotcarAssembly` names every
    potential, and the same record is written next to the POTCAR as
    ``<POTCAR>.provenance.json`` unless *provenance* names another file. A species
    named in *variants* gets exactly that variant directory, never a fallback, and
    its choice is recorded with ``override`` set. The POTCAR is replaced atomically,
    so an interrupted assembly never leaves a partial file a rerun would accept.

    :param library: Search this pseudopotential library root.
    :param poscar: Read species names from this POSCAR.
    :param output: Write the assembled POTCAR to this path.
    :param suffix_preference: Try these species suffixes in order.
    :param provenance: Write provenance to this path, or beside the POTCAR when unset.
    :param variants: Use these variant directories for the named species, as accepted by
        :func:`parse_potcar_variants`, instead of the suffix policy.
    :return: The assembled POTCAR and its provenance.
    :raises FileNotFoundError: If a species has no matching potential, or a named variant is missing.
    :raises ValueError: If *variants* is malformed.
    """

    root = Path(library).expanduser().resolve()
    header = read_poscar_header(poscar)
    suffixes = tuple(suffix_preference)
    overrides = parse_potcar_variants(variants)
    pieces: list[bytes] = []
    choices: list[PotcarChoice] = []
    for species in header.species:
        found: Path | None = None
        variant = ""
        override = species in overrides
        for suffix in (overrides[species][len(species) :],) if override else suffixes:
            directory = root / f"{species}{suffix}"
            for filename in ("POTCAR", "POTCAR.gz", "POTCAR.bz2", "POTCAR.xz", "POTCAR.lzma", "POTCAR.Z"):
                candidate = directory / filename
                if candidate.is_file():
                    found = candidate
                    variant = suffix
                    break
            if found is not None:
                break
        if found is None and override:
            raise FileNotFoundError(f"no pseudopotential {overrides[species]!r} for species {species!r} below {root}")
        if found is None:
            raise FileNotFoundError(f"no pseudopotential found for species {species!r} below {root}")
        content = _read_potential(found)
        pieces.append(content)
        titel = re.search(r"^\s*TITEL\s*=\s*(.+)$", content.decode("utf-8", errors="replace"), re.MULTILINE)
        choices.append(
            PotcarChoice(
                species,
                f"{species}{variant}",
                variant,
                found,
                sha256_file(found),
                None if titel is None else titel.group(1).strip(),
                override,
            )
        )
    destination = Path(output)
    _write_bytes_atomic(destination, b"".join(pieces))
    record = (
        Path(provenance) if provenance is not None else destination.with_name(f"{destination.name}.provenance.json")
    )
    assembly = PotcarAssembly(destination, root, tuple(choices), record)
    write_json_atomic(record, assembly.as_mapping())
    _LOGGER.info(
        "assembled %s from %s: %s",
        destination,
        root,
        ", ".join(f"{item.species}->{item.variant}" for item in choices),
    )
    return assembly


def contcar_to_poscar(
    contcar: str | os.PathLike[str] = "CONTCAR",
    *,
    reference: str | os.PathLike[str] = "POSCAR",
    output: str | os.PathLike[str] = "POSCAR",
) -> Path:
    """Replace CONTCAR's comment with the reference POSCAR comment.

    A missing CONTCAR or reference is read from its compressed copy.

    :param contcar: Read the relaxed structure from this CONTCAR path.
    :param reference: Read the replacement comment from this POSCAR path.
    :param output: Write the resulting POSCAR to this path.
    :return: The written POSCAR path.
    :raises ValueError: If either input file is empty.
    """

    from .archive import _read_text  # deferred: archive imports this module

    reference_lines = _read_text(Path(reference)).splitlines(keepends=True)
    lines = _read_text(Path(contcar)).splitlines(keepends=True)
    if not reference_lines or not lines:
        raise ValueError("CONTCAR and reference POSCAR must both be nonempty")
    destination = Path(output)
    # Bytes as built, as before: the text writer would carry an existing output's CRLF line ends over.
    _write_bytes_atomic(destination, (reference_lines[0].rstrip("\r\n") + "\n" + "".join(lines[1:])).encode("utf-8"))
    return destination


def _position_rows(lines: Sequence[str], header: PoscarHeader) -> tuple[str, range]:
    """Return a VASP-5 POSCAR's coordinate-mode line and the indices of its site rows."""

    mode = 7
    if len(lines) > mode and lines[mode].strip().lower().startswith("s"):
        mode += 1
    if len(lines) <= mode:
        raise ValueError("POSCAR has no coordinate mode")
    rows = range(mode + 1, mode + 1 + sum(header.counts))
    if len(lines) < rows.stop:
        raise ValueError("POSCAR has fewer coordinate rows than declared atoms")
    return lines[mode], rows


def _negated(lexeme: str) -> str:
    """Return the decimal *lexeme* negated as text, leaving a zero as written."""

    if float(lexeme) == 0:
        return lexeme
    if lexeme[0] in "+-":
        return lexeme[1:] if lexeme[0] == "-" else f"-{lexeme[1:]}"
    return f"-{lexeme}"


def normalize_poscar_handedness(path: str | os.PathLike[str] = "POSCAR") -> Path:
    """Make a left-handed POSCAR lattice right-handed without moving sites.

    A lattice with a negative determinant has its three rows negated, which
    makes it right-handed; in ``Direct`` mode every site's three fractional
    coordinates are negated too, so each Cartesian position is unchanged.
    ``Cartesian`` sites are already independent of the lattice and stay as
    written. Numbers are negated as text, so nothing is rounded, and trailing
    tokens such as selective-dynamics flags are kept. Anything after the site
    rows is copied verbatim: that is exact for Cartesian initial velocities, the
    form VASP writes, but a lattice-velocity, ``Direct`` velocity or
    predictor-corrector block is not transformed. A right-handed POSCAR is left
    untouched.

    :param path: Normalize the POSCAR file at this path.
    :return: The normalized POSCAR path.
    :raises ValueError: If the POSCAR or one of its site rows is malformed.
    """

    destination = Path(path)
    lines = destination.read_text(encoding="utf-8").splitlines()
    header = read_poscar_header(destination)
    determinant = _dot(header.lattice[0], _cross(header.lattice[1], header.lattice[2]))
    if determinant >= 0:
        return destination
    mode, rows = _position_rows(lines, header)
    # ponytail: trailing velocity/predictor blocks are copied as is; transform them if a
    # left-handed MD restart with lattice or Direct velocities ever has to be normalized.
    for index in [*range(2, 5), *(rows if mode.strip()[:1].lower() not in ("c", "k") else ())]:
        fields = lines[index].split()
        if len(fields) < 3:
            raise ValueError(f"invalid POSCAR row {index + 1}")
        try:
            lines[index] = " ".join([*(_negated(field) for field in fields[:3]), *fields[3:]])
        except ValueError as exc:
            raise ValueError(f"invalid POSCAR row {index + 1}") from exc
    _write_text_atomic(destination, "\n".join(lines) + "\n")
    return destination


def scale_poscar_lattice(
    factor: float,
    path: str | os.PathLike[str] = "POSCAR",
) -> Path:
    """Scale POSCAR's lattice lengths by a positive linear factor, for either form of the scale line.

    :param factor: Scale every lattice length by this positive finite value; a negative
        (target volume) scale line is multiplied by its cube.
    :param path: Update the POSCAR file at this path.
    :return: The updated POSCAR path.
    :raises ValueError: If the factor or POSCAR scale line is invalid.
    """

    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("lattice scale factor must be positive and finite")
    destination = Path(path)
    lines = destination.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError("POSCAR has no scale line")
    try:
        scale = float(lines[1].split()[0])
    except (IndexError, ValueError) as exc:
        raise ValueError("POSCAR has an invalid scale line") from exc
    if scale == 0:
        raise ValueError("POSCAR has an invalid scale line")
    lines[1] = f"{scale * (factor**3 if scale < 0 else factor):.16g}"
    _write_text_atomic(destination, "\n".join(lines) + "\n")
    return destination


def derive_seed(entropy: str) -> int:
    """Derive one reproducible 63-bit seed from a caller-supplied string.

    The string is the caller's own identity of the perturbation — an attempt
    ordinal, a job key, a remedy step — so the same attempt always derives the
    same seed and two different attempts derive different ones, without anything
    reading a clock or a global random state.

    :param entropy: Identify the perturbation with this nonempty string.
    :return: The reproducible seed.
    :raises ValueError: If entropy is not a nonempty string.
    """

    if not isinstance(entropy, str) or not entropy:
        raise ValueError("seed entropy must be a nonempty string")
    return int.from_bytes(hashlib.sha256(entropy.encode("utf-8")).digest()[:8], "big") >> 1


def rattle_poscar(
    path: str | os.PathLike[str] = "POSCAR",
    *,
    amplitude: float = 0.01,
    seed: int | None = None,
    entropy: str | None = None,
) -> Path:
    """Apply a deterministic bounded perturbation to POSCAR site coordinates.

    A perturbation has to be reproducible *and* different between two attempts of
    the same calculation, so this function never invents entropy of its own:
    either *seed* names the stream explicitly, or *entropy* is a string
    :func:`derive_seed` turns into one — typically something attempt-derived, such
    as ``f"{job_key}:{attempt_ordinal}"``. Giving neither is refused rather than
    silently repeated, because two retries that rattle identically are two
    identical calculations.

    :param path: Update site coordinates in this POSCAR.
    :param amplitude: Bound each coordinate perturbation by this value.
    :param seed: Use this random seed when supplied.
    :param entropy: Derive a seed from this string when supplied.
    :return: The updated POSCAR path.
    :raises ValueError: If the perturbation settings or coordinate rows are invalid.
    """

    if not math.isfinite(amplitude) or amplitude < 0:
        raise ValueError("rattle amplitude must be finite and nonnegative")
    if seed is None and entropy is None:
        raise ValueError(
            "rattle_poscar needs an explicit seed or an entropy string to derive one from; "
            "pass entropy=f'{job_key}:{attempt_ordinal}' to make every retry differ reproducibly"
        )
    if entropy is not None:
        seed = derive_seed(entropy if seed is None else f"{seed}:{entropy}")
    destination = Path(path)
    lines = destination.read_text(encoding="utf-8").splitlines()
    header = read_poscar_header(destination)
    _, rows = _position_rows(lines, header)
    generator = random.Random(seed)
    for index in rows:
        fields = lines[index].split()
        if len(fields) < 3:
            raise ValueError(f"invalid POSCAR coordinate row {index + 1}")
        values = [float(fields[column]) + generator.uniform(-amplitude, amplitude) for column in range(3)]
        lines[index] = " ".join([*(f"{value:.14f}" for value in values), *fields[3:]])
    _write_text_atomic(destination, "\n".join(lines) + "\n")
    return destination


#: Every atomic writer's temporary is ``.<name>.<8 random characters>`` plus this suffix, so
#: :func:`httk.codes.vasp.finalize_outputs` can recognize and remove one a crash left behind.
_TEMPORARY_SUFFIX = ".httk-tmp"


def _write_text_atomic(path: Path, value: str) -> None:
    """Atomically replace ``path`` with ``value``, keeping an existing file's mode and CRLF line ends."""

    try:
        crlf = b"\r\n" in path.read_bytes()
    except FileNotFoundError:
        crlf = False
    _write_bytes_atomic(path, (value.replace("\n", "\r\n") if crlf else value).encode("utf-8"))


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    """Atomically replace ``path`` with ``data``, keeping an existing file's mode (else the umask default)."""

    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        mode = 0o666 & ~_umask()
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=_TEMPORARY_SUFFIX, dir=path.parent)
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _umask() -> int:
    """Return the process umask."""

    # /proc reads it without the os.umask set-and-restore round trip, which races other threads.
    try:
        for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
            if line.startswith("Umask:"):
                return int(line.split()[1], 8)
    except OSError:
        pass
    current = os.umask(0o077)
    os.umask(current)
    return current


def calculate_nbands(
    *,
    poscar: str | os.PathLike[str] = "POSCAR",
    potcar: str | os.PathLike[str] = "POTCAR",
    incar: str | os.PathLike[str] = "INCAR",
    divisor: int | None = None,
    magmom: str | None = None,
) -> int:
    """Calculate a conservative VASP band count from input metadata.

    This is an optional estimate for callers who want one; input preparation no
    longer applies it, so an INCAR without ``NBANDS`` gets VASP's own default,
    which the launch wrapper rounds to the band-group count. The count is a heuristic, deliberately generous margin over VASP's own
    default of roughly half the valence electrons plus half the atom count: too
    few bands is a run that stops with ``TOO FEW BANDS`` or converges to the wrong
    state, while a handful of extra empty bands costs only time. The spin-polarized
    branch adds ``0.6 * electrons`` plus a magnetization- or atom-count-derived
    margin, and the maximum of the candidate formulas wins; the numbers themselves
    are empirical defaults carried over from *httk* v1. The result is rounded up to
    an even number, and to a multiple of *divisor* when a parallel band divisor
    (``NPAR``) is in play, because VASP would otherwise round NBANDS up itself and
    report a changed value.

    :param poscar: Read species and atom counts from this POSCAR.
    :param potcar: Read valence counts from this POTCAR.
    :param incar: Read spin and magnetization tags from this INCAR.
    :param divisor: Round the result up to a multiple of this positive divisor.
    :param magmom: Use this ``MAGMOM`` for ``ISPIN = 2`` instead of the INCAR's, or, when the INCAR sets none,
        instead of :func:`suggested_magnetic_moments` (the POSCAR comment's override, else VASP's one per ion).
    :return: The conservative even band count.
    :raises ValueError: If the divisor or required input metadata is invalid.
    """

    if divisor is not None and (isinstance(divisor, bool) or divisor < 1):
        raise ValueError("NBANDS divisor must be a positive integer")
    header = read_poscar_header(poscar)
    electrons = _valence_electrons(header, potcar)
    tags = read_incar(incar)
    ispin = int(float(tags.get("ISPIN", "1")))
    natoms = max(6, sum(header.counts))
    candidates: tuple[int, ...]
    if ispin == 2:
        if magmom is None:
            magmom = tags.get("MAGMOM", suggested_magnetic_moments(poscar))
        magnetic = _expanded_sum(magmom)
        candidates = (
            math.floor(0.6 * electrons + 1) + math.ceil(natoms / 2),
            math.floor(0.6 * electrons + 1) + math.ceil(abs(magnetic) / 2),
            math.floor(0.6 * electrons + 1) + 20,
        )
    else:
        candidates = (
            math.floor(electrons / 2 + 2) + math.ceil(natoms / 2),
            math.ceil(electrons / 2) + 20,
        )
    result = max(candidates)
    if result % 2:
        result += 1
    if divisor is not None and result % divisor:
        result += divisor - result % divisor
    return result


def _valence_electrons(header: PoscarHeader, potcar: str | os.PathLike[str]) -> float:
    """Return the valence electron count: each species' POTCAR ``ZVAL`` times its POSCAR atom count."""

    text = Path(potcar).read_text(encoding="utf-8", errors="replace")
    zvals = [float(value) for value in re.findall(r"\bZVAL\s*=\s*([-+0-9.Ee]+)", text)]
    if len(zvals) < len(header.counts):
        raise ValueError("POTCAR contains fewer ZVAL entries than POSCAR species")
    return sum(count * zval for count, zval in zip(header.counts, zvals, strict=False))


def _expanded_sum(value: str) -> float:
    total = 0.0
    for item in value.split():
        if "*" in item:
            count, number = item.split("*", 1)
            total += int(count) * float(number)
        else:
            total += float(item)
    return total


def potcar_summary(
    path: str | os.PathLike[str] = "POTCAR",
    output: str | os.PathLike[str] = "POTCAR.summary",
) -> Path:
    """Write a non-potential metadata summary suitable for logs.

    :param path: Read POTCAR metadata from this path.
    :param output: Write the summary to this path.
    :return: The written summary path.
    """

    destination = Path(output)
    _write_text_atomic(destination, _potcar_summary_text(Path(path).read_text(encoding="utf-8", errors="replace")))
    return destination


def _potcar_summary_text(text: str) -> str:
    """Return the :func:`potcar_summary` of POTCAR ``text``."""

    blocks: list[str] = []
    for block in re.split(r"(?=^\s*TITEL\s*=)", text, flags=re.MULTILINE):
        if "TITEL" not in block:
            continue
        keep: list[str] = []
        for line in block.splitlines():
            if re.match(r"^\s*(TITEL|POMASS|ZVAL|ENMAX|ENMIN|LEXCH|EATOM)\b", line):
                keep.append(line.rstrip())
        if keep:
            blocks.append("\n".join(keep))
    return "\n\n".join(blocks) + ("\n" if blocks else "")


@dataclass(frozen=True)
class VaspPreparationOptions:
    """Options for dependency-free VASP input preparation.

    ``accuracy_per_atom`` is the target total-energy accuracy in eV per atom:
    ``EDIFFG`` is set to that budget for the whole cell and ``EDIFF`` to the same
    budget divided by ``ediff_margin``, so the electronic loop converges roughly
    one and a half orders of magnitude tighter than the ionic loop it feeds. The
    margin of ``33`` is a heuristic, empirical default carried over from *httk*
    v1, not a derived quantity.

    :param kpoint_density: Set the reciprocal-length k-point density.
    :param centering: Select the automatic k-point centering.
    :param accuracy_per_atom: Set the target total-energy accuracy, or disable derived accuracy tags when unset.
    :param ediff_margin: Divide the cell accuracy by this margin for ``EDIFF``.
    :param pseudopotential_library: Assemble POTCAR from this library when set.
    :param potcar_variants: Pin these species to the named variant directories (``{"Hf": "Hf_pv"}``)
        instead of the suffix policy; see :func:`parse_potcar_variants`.
    :param parallel_tag: Set the selected parallel INCAR tag when set.
    :param parallel_value: Set the value for the selected parallel tag.
    :param normalize_handedness: Normalize a left-handed POSCAR before preparation.
    :param incar_tags: Apply these explicit INCAR tags before derived defaults; a ``None`` value removes the tag
        and suppresses its derived default, leaving it to VASP. ``MAGMOM`` is derived only from a POSCAR
        ``[MAGMOM=...]`` comment and ``NBANDS`` never, so VASP's defaults apply unless these tags set them.
    """

    kpoint_density: float = 20.0
    centering: str = DEFAULT_KPOINT_CENTERING
    accuracy_per_atom: float | None = 0.001
    ediff_margin: float = 33.0
    pseudopotential_library: str | os.PathLike[str] | None = None
    parallel_tag: str | None = None
    parallel_value: int | None = None
    normalize_handedness: bool = True
    incar_tags: Mapping[str, object] = field(default_factory=dict)
    potcar_variants: Mapping[str, str] = field(default_factory=dict)


def prepare_vasp_inputs(
    options: VaspPreparationOptions | None = None,
    *,
    directory: str | os.PathLike[str] = ".",
) -> dict[str, object]:
    """Prepare POSCAR, POTCAR, KPOINTS, and INCAR with recorded choices.

    ``incar_tags`` is applied to the INCAR first and wins over everything derived
    afterwards: the derived values are defaults for what the caller did not say,
    so an explicit ``EDIFF`` or ``MAGMOM`` survives preparation. A ``None`` value
    asks for VASP's own default: the tag is removed from the INCAR (the template's
    assignment included) and nothing is derived for it. ``MAGMOM`` is written only
    from a POSCAR ``[MAGMOM=...]`` comment and ``NBANDS`` is never derived, so by
    default VASP's own apply: one Bohr magneton per ion, and its default band
    count, which the launch wrapper rounds to the band-group count. The returned
    ``incar_updates`` holds exactly the derived tags written into the INCAR.

    :param options: Use these preparation options, or their defaults when unset.
    :param directory: Prepare the VASP inputs in this directory.
    :return: A record of prepared files and selected input choices.
    :raises ValueError: If the workdir, options, or input metadata is invalid.
    """

    if options is None:
        options = VaspPreparationOptions()

    # Imported lazily to keep the input helpers a leaf module: ``diagnostics``
    # imports :func:`_write_text_atomic` from here, so importing it at module
    # scope would close a cycle.
    from .diagnostics import validate_vasp_workdir

    root = validate_vasp_workdir(directory)
    poscar = root / "POSCAR"
    incar = root / "INCAR"
    if options.normalize_handedness:
        normalize_poscar_handedness(poscar)
    explicit = {str(name).strip().upper(): value for name, value in options.incar_tags.items()}
    if explicit:
        update_incar(explicit, incar)
    potcar: dict[str, object] | None = None
    if options.pseudopotential_library is not None:
        potcar = assemble_potcar(
            options.pseudopotential_library,
            poscar=poscar,
            output=root / "POTCAR",
            variants=options.potcar_variants,
        ).as_mapping()
    grid = automatic_kpoint_grid(options.kpoint_density, poscar=poscar)
    write_automatic_kpoints(grid, root / "KPOINTS", centering=options.centering)
    updates: dict[str, object] = {}
    header = read_poscar_header(poscar)
    if options.accuracy_per_atom is not None:
        atoms = sum(header.counts)
        updates["EDIFF"] = max(options.accuracy_per_atom * atoms / options.ediff_margin, 1e-6)
        updates["EDIFFG"] = max(options.accuracy_per_atom * atoms, 1e-4)
    magmom = _magmom_override(header)
    if magmom is not None and "MAGMOM" not in explicit and "MAGMOM" not in read_incar(incar):
        updates["MAGMOM"] = magmom
    if options.parallel_tag is not None:
        if options.parallel_tag not in {"NPAR", "NCORE", "KPAR"}:
            raise ValueError("parallel_tag must be NPAR, NCORE, or KPAR")
        if options.parallel_value is None or options.parallel_value < 1:
            raise ValueError("parallel_value must be a positive integer")
        updates[options.parallel_tag] = options.parallel_value
    updates = {name: value for name, value in updates.items() if name not in explicit}
    if updates:
        update_incar(updates, incar)
    result: dict[str, object] = {"kpoint_grid": grid, "incar_updates": updates, "incar_tags": explicit}
    if potcar is not None:
        result["potcar"] = potcar
    return result
