import { gzipSync } from 'node:zlib';
import { describe, expect, it, vi } from 'vitest';
import { parseNifti } from '../src/services/niftiService';
import { fetchArtifact, fetchResultMetadata } from '../src/services/resultsApi';
import { assertSameGrid, extractSlice, segmentationPixels } from '../src/utils/sliceUtils';
import type { NiftiVolume } from '../src/types/imaging';

function makeNifti(compressed = false, flipped = false, binary = false) {
  const buffer = new ArrayBuffer(352 + (binary ? 2 : 2 * 3 * 2 * 2));
  const view = new DataView(buffer);
  view.setInt32(0, 348, true);
  view.setInt16(40, 3, true); view.setInt16(42, 2, true); view.setInt16(44, 3, true); view.setInt16(46, 2, true);
  view.setUint16(70, binary ? 1 : 4, true); view.setUint16(72, binary ? 1 : 16, true);
  view.setFloat32(80, 1, true); view.setFloat32(84, 1, true); view.setFloat32(88, 1, true); view.setFloat32(92, 1, true);
  view.setFloat32(108, 352, true); view.setFloat32(112, binary ? 0 : 2, true); view.setFloat32(116, binary ? 0 : 10, true);
  view.setUint16(254, 1, true);
  view.setFloat32(280, flipped ? -1 : 1, true); view.setFloat32(296, 0, true); view.setFloat32(312, 0, true);
  view.setFloat32(284, 0, true); view.setFloat32(300, 1, true); view.setFloat32(316, 0, true);
  view.setFloat32(288, 0, true); view.setFloat32(304, 0, true); view.setFloat32(320, 1, true);
  new Uint8Array(buffer, 344, 4).set([110, 43, 49, 0]);
  if (binary) new Uint8Array(buffer, 352, 2).set([0b10101010, 0b00000001]);
  else for (let i = 0; i < 12; i++) view.setInt16(352 + i * 2, i, true);
  if (!compressed) return buffer;
  const zipped = gzipSync(new Uint8Array(buffer));
  return zipped.buffer.slice(zipped.byteOffset, zipped.byteOffset + zipped.byteLength);
}

describe('browser NIfTI parsing', () => {
  it.each([false, true])('reads NIfTI-1 voxel values and scaling (compressed=%s)', compressed => {
    const volume = parseNifti(makeNifti(compressed));
    expect(volume.dims).toEqual([2, 3, 2]);
    expect(volume.spacing).toEqual([1, 1, 1]);
    expect(Array.from(volume.data.slice(0, 4))).toEqual([10, 12, 14, 16]);
    expect(volume.affine[0][0]).toBe(1);
  });

  it('reads packed binary voxels including the final partial byte', () => {
    const volume = parseNifti(makeNifti(false, false, true));
    expect(Array.from(volume.data)).toEqual([0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0]);
  });

  it('uses affine direction signs when extracting standard RAS slices', () => {
    const volume = parseNifti(makeNifti(false, true));
    const axial = extractSlice(volume, 'axial', 0);
    expect(axial.width).toBe(2);
    expect(axial.values[0]).toBe(20);
    expect(axial.values[1]).toBe(18);
  });

  it('rejects malformed or oblique files with a readable error', () => {
    expect(() => parseNifti(new ArrayBuffer(12))).toThrow(/supported NIfTI|corrupted/);
    const oblique = makeNifti();
    new DataView(oblique).setFloat32(280, 0.7, true);
    new DataView(oblique).setFloat32(284, 0.7, true);
    expect(() => parseNifti(oblique)).toThrow(/oblique spatial axes/);
  });
});

describe('slice and overlay utilities', () => {
  const volume: NiftiVolume = { data: new Float32Array([0, 1, 2, 3, 4, 5, 6, 7]), dims: [2, 2, 2], spacing: [1, 1, 1], affine: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], min: 0, max: 7 };
  it.each(['axial', 'coronal', 'sagittal'] as const)('extracts a correctly sized %s plane', orientation => {
    const image = extractSlice(volume, orientation, 0);
    expect(image.width).toBe(2); expect(image.height).toBe(2); expect(image.values.length).toBe(4);
    const expected = { axial: [2, 3, 0, 1], coronal: [4, 5, 0, 1], sagittal: [4, 6, 0, 2] }[orientation];
    expect(Array.from(image.values)).toEqual(expected);
  });
  it('rejects nonmatching affine or dimensions rather than stretching overlays', () => {
    expect(() => assertSameGrid(volume, { ...volume, dims: [2, 2, 3] }, 'Segmentation')).toThrow(/dimensions/);
    expect(() => assertSameGrid(volume, { ...volume, affine: [[2, 0, 0, 0], ...volume.affine.slice(1)] }, 'Segmentation')).toThrow(/alignment/);
  });
  it('uses transparent background and distinct label colors', () => {
    const pixels = segmentationPixels(new Float32Array([0, 1, 2, 3]), 0.5);
    expect(pixels[3]).toBe(0);
    expect(pixels[7]).toBe(128); expect(pixels[11]).toBe(128); expect(pixels[15]).toBe(128);
    expect(new Set([pixels[4], pixels[8], pixels[12]]).size).toBe(3);
  });
});

describe('result retrieval errors', () => {
  it('rejects invalid result IDs without requesting the API', async () => {
    const request = vi.fn(); vi.stubGlobal('fetch', request);
    await expect(fetchResultMetadata('../bad')).rejects.toThrow(/invalid/);
    expect(request).not.toHaveBeenCalled();
    vi.unstubAllGlobals();
  });
  it('reports missing result metadata and artifacts without leaking server details', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('', { status: 404 })));
    await expect(fetchResultMetadata('012345abcdef')).rejects.toThrow(/unavailable or has expired/);
    await expect(fetchArtifact('/results/012345abcdef/files/t1n.nii.gz')).rejects.toThrow(/image file is missing/);
    vi.unstubAllGlobals();
  });
});
