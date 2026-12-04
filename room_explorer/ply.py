"""Read and write the vertex data in binary little-endian splat PLY files."""

from os import fstat
from pathlib import Path

import numpy as np


PROPERTY_TYPES = {
    'char': 'i1', 'uchar': 'u1', 'short': 'i2', 'ushort': 'u2',
    'int': 'i4', 'uint': 'u4', 'float': 'f4', 'double': 'f8',
}
NUMPY_TYPES = {
    **PROPERTY_TYPES,
    'int8': 'i1', 'uint8': 'u1', 'int16': 'i2', 'uint16': 'u2',
    'int32': 'i4', 'uint32': 'u4', 'float32': 'f4', 'float64': 'f8',
}
PLY_TYPES = {dtype: name for name, dtype in PROPERTY_TYPES.items()}


def read_ply(path: Path) -> np.ndarray:
    """Read all scalar vertex properties in their original order."""
    with path.open('rb') as stream:
        if stream.readline().strip() != b'ply' or stream.readline().strip() != b'format binary_little_endian 1.0':
            raise ValueError(f'{path.name}: expected a binary little-endian PLY')

        count = None
        fields = []
        in_vertex = False
        for line in stream:
            tokens = line.decode('ascii').split()
            if tokens == ['end_header']:
                break
            if tokens[:1] == ['element']:
                if len(tokens) != 3:
                    raise ValueError(f'{path.name}: invalid element definition')
                in_vertex = tokens[1] == 'vertex'
                if in_vertex:
                    count = int(tokens[2])
                elif count is None and int(tokens[2]) != 0:
                    raise ValueError(f'{path.name}: vertices must be the first populated element')
            elif in_vertex and tokens[:1] == ['property']:
                if len(tokens) != 3 or tokens[1] not in NUMPY_TYPES:
                    raise ValueError(f'{path.name}: unsupported vertex property {line.strip()!r}')
                fields.append((tokens[2], '<' + NUMPY_TYPES[tokens[1]]))
        else:
            raise ValueError(f'{path.name}: missing end_header')

        if count is None or count < 0 or not fields:
            raise ValueError(f'{path.name}: missing or invalid vertex definition')
        dtype = np.dtype(fields)
        available = fstat(stream.fileno()).st_size - stream.tell()
        if available < count * dtype.itemsize:
            raise ValueError(f'{path.name}: truncated vertex data')
        return np.fromfile(stream, dtype=dtype, count=count)


def write_ply(path: Path, rows: np.ndarray, *, comment: str | None = None) -> None:
    """Write structured rows as packed vertices without copying the file into memory."""
    header = ['ply', 'format binary_little_endian 1.0']
    if comment:
        header.append(f'comment {comment}')
    header.append(f'element vertex {len(rows)}')
    fields = []
    for name in rows.dtype.names:
        dtype = rows.dtype[name]
        type_code = dtype.str[1:]
        header.append(f'property {PLY_TYPES[type_code]} {name}')
        fields.append((name, '<' + type_code))
    header.append('end_header')
    with path.open('wb') as stream:
        stream.write(('\n'.join(header) + '\n').encode('ascii'))
        rows.astype(np.dtype(fields), copy=False).tofile(stream)
