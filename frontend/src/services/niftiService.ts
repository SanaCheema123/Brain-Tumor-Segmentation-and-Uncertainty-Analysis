import * as nifti from 'nifti-reader-js';
import type { NiftiVolume } from '../types/imaging';

export function parseNifti(buffer: ArrayBuffer): NiftiVolume {
  try {
    const data = nifti.isCompressed(buffer) ? nifti.decompress(buffer) : buffer;
    if (!(data instanceof ArrayBuffer) || !nifti.isNIFTI(data)) throw new Error('The file is not a supported NIfTI image.');
    const header = nifti.readHeader(data);
    const dims = [header.dims[1], header.dims[2], header.dims[3]] as [number, number, number];
    if (dims.some(value => !Number.isInteger(value) || value < 1) || header.dims[0] !== 3) throw new Error('Only three-dimensional NIfTI volumes are supported.');
    const count = dims[0] * dims[1] * dims[2];
    if (!Number.isSafeInteger(count) || count > 128 * 1024 * 1024) throw new Error('This NIfTI volume is larger than the viewer can safely display.');
    const affine = header.affine;
    if (!affine || affine.length !== 4 || affine.some(row => row.length !== 4 || row.some(value => !Number.isFinite(value)))) throw new Error('This NIfTI file has invalid spatial metadata.');
    assertAxisAligned(affine);
    // nifti-reader-js computes binary image length with fractional bytes; read
    // packed DT_BINARY data directly to preserve the final partial byte.
    const image = header.datatypeCode === 1
      ? data.slice(header.vox_offset, header.vox_offset + Math.ceil(count / 8))
      : nifti.readImage(header, data);
    const view = new DataView(image);
    const values = new Float32Array(count);
    const bytes = header.datatypeCode === 1 ? 0.125 : header.numBitsPerVoxel / 8;
    const expected = header.datatypeCode === 1 ? Math.ceil(count / 8) : count * bytes;
    if (!(bytes > 0) || image.byteLength < expected) throw new Error('The NIfTI voxel data is incomplete or uses an unsupported datatype.');
    const slope = header.scl_slope === 0 ? 1 : header.scl_slope;
    const intercept = header.scl_slope === 0 ? 0 : header.scl_inter;
    let min = Infinity, max = -Infinity;
    for (let i = 0; i < count; i++) {
      const raw = readVoxel(view, i, header.datatypeCode, header.littleEndian);
      const value = raw * slope + intercept;
      if (!Number.isFinite(value)) throw new Error('This NIfTI image contains invalid voxel values.');
      values[i] = value;
      min = Math.min(min, value);
      max = Math.max(max, value);
    }
    if (min === max) throw new Error('This NIfTI volume has no displayable intensity range.');
    return { data: values, dims, spacing: [Math.abs(header.pixDims[1]), Math.abs(header.pixDims[2]), Math.abs(header.pixDims[3])], affine, min, max };
  } catch (error) {
    if (error instanceof Error && (error.message.startsWith('The file') || error.message.startsWith('Only') || error.message.startsWith('This NIfTI') || error.message.startsWith('This file') || error.message.startsWith('This scan'))) throw error;
    throw new Error('The NIfTI image is corrupted or uses an unsupported format.');
  }
}

function assertAxisAligned(affine: number[][]) {
  const used = new Set<number>();
  for (let voxelAxis = 0; voxelAxis < 3; voxelAxis++) {
    const column = [affine[0][voxelAxis], affine[1][voxelAxis], affine[2][voxelAxis]];
    const length = Math.hypot(...column);
    if (!Number.isFinite(length) || length <= 0) throw new Error('This NIfTI file has invalid spatial metadata.');
    const worldAxis = column.map(Math.abs).indexOf(Math.max(...column.map(Math.abs)));
    if (used.has(worldAxis) || Math.abs(column[worldAxis]) / length < 0.999) throw new Error('This scan uses oblique spatial axes. The viewer currently requires axis-aligned MRI volumes to preserve slice alignment.');
    used.add(worldAxis);
  }
}

function readVoxel(view: DataView, index: number, datatype: number, littleEndian: boolean): number {
  switch (datatype) {
    case 1: return (view.getUint8(Math.floor(index / 8)) >> (index % 8)) & 1;
    case 2: return view.getUint8(index);
    case 4: return view.getInt16(index * 2, littleEndian);
    case 8: return view.getInt32(index * 4, littleEndian);
    case 16: return view.getFloat32(index * 4, littleEndian);
    case 64: return view.getFloat64(index * 8, littleEndian);
    case 256: return view.getInt8(index);
    case 512: return view.getUint16(index * 2, littleEndian);
    case 768: return view.getUint32(index * 4, littleEndian);
    case 1024: return Number(view.getBigInt64(index * 8, littleEndian));
    case 1280: return Number(view.getBigUint64(index * 8, littleEndian));
    default: throw new Error('This NIfTI image uses an unsupported voxel datatype.');
  }
}
