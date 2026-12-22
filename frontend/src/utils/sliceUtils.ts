import type { NiftiVolume, Orientation } from '../types/imaging';

type Plane = { horizontalWorld: number; verticalWorld: number; normalWorld: number };
const planes: Record<Orientation, Plane> = {
  axial: { horizontalWorld: 0, verticalWorld: 1, normalWorld: 2 },
  coronal: { horizontalWorld: 0, verticalWorld: 2, normalWorld: 1 },
  sagittal: { horizontalWorld: 1, verticalWorld: 2, normalWorld: 0 },
};

function voxelAxisForWorld(volume: NiftiVolume, worldAxis: number) {
  let axis = 0;
  for (let candidate = 1; candidate < 3; candidate++) {
    if (Math.abs(volume.affine[worldAxis][candidate]) > Math.abs(volume.affine[worldAxis][axis])) axis = candidate;
  }
  return { axis, sign: Math.sign(volume.affine[worldAxis][axis]) || 1 };
}

export function sliceCount(volume: NiftiVolume, orientation: Orientation) {
  return volume.dims[voxelAxisForWorld(volume, planes[orientation].normalWorld).axis];
}

export function extractSlice(volume: NiftiVolume, orientation: Orientation, slice: number): { width: number; height: number; values: Float32Array } {
  const plane = planes[orientation];
  const horizontal = voxelAxisForWorld(volume, plane.horizontalWorld);
  const vertical = voxelAxisForWorld(volume, plane.verticalWorld);
  const normal = voxelAxisForWorld(volume, plane.normalWorld);
  const width = volume.dims[horizontal.axis], height = volume.dims[vertical.axis];
  if ([horizontal.axis, vertical.axis, normal.axis].some((axis, i, list) => list.indexOf(axis) !== i)) throw new Error('NIfTI orientation metadata does not define three independent image axes.');
  const normalIndex = normal.sign > 0 ? slice : volume.dims[normal.axis] - 1 - slice;
  const values = new Float32Array(width * height);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const coords = [0, 0, 0];
      coords[horizontal.axis] = horizontal.sign > 0 ? column : width - 1 - column;
      coords[vertical.axis] = vertical.sign > 0 ? height - 1 - row : row;
      coords[normal.axis] = normalIndex;
      values[row * width + column] = volume.data[coords[0] + volume.dims[0] * (coords[1] + volume.dims[1] * coords[2])];
    }
  }
  return { width, height, values };
}

export function assertSameGrid(first: NiftiVolume, second: NiftiVolume, label: string) {
  if (first.dims.some((dim, index) => dim !== second.dims[index])) throw new Error(`${label} does not have the same voxel dimensions as the MRI. It will not be overlaid.`);
  if (first.affine.some((row, r) => row.some((value, c) => Math.abs(value - second.affine[r][c]) > 1e-3))) throw new Error(`${label} does not share the MRI spatial alignment. It will not be overlaid.`);
}

export function displayRange(volume: NiftiVolume) {
  return { min: volume.min, max: volume.max, level: (volume.max + volume.min) / 2, width: Math.max(volume.max - volume.min, 1e-6) };
}

export function intensityPixels(values: Float32Array, low: number, high: number) {
  const rgba = new Uint8ClampedArray(values.length * 4);
  const range = Math.max(high - low, 1e-8);
  for (let i = 0; i < values.length; i++) {
    const gray = Math.max(0, Math.min(255, Math.round((values[i] - low) / range * 255)));
    const offset = i * 4; rgba[offset] = gray; rgba[offset + 1] = gray; rgba[offset + 2] = gray; rgba[offset + 3] = 255;
  }
  return rgba;
}

const labelColors: Record<number, [number, number, number]> = { 1: [45, 212, 191], 2: [88, 166, 245], 3: [239, 158, 65] };
export function segmentationPixels(values: Float32Array, opacity: number) {
  const rgba = new Uint8ClampedArray(values.length * 4);
  for (let i = 0; i < values.length; i++) {
    const color = labelColors[Math.round(values[i])];
    if (!color) continue;
    const offset = i * 4; rgba[offset] = color[0]; rgba[offset + 1] = color[1]; rgba[offset + 2] = color[2]; rgba[offset + 3] = Math.round(opacity * 255);
  }
  return rgba;
}

export function uncertaintyPixels(values: Float32Array, opacity: number) {
  const stride = Math.max(1, Math.ceil(values.length / 65536));
  const positives: number[] = [];
  for (let i = 0; i < values.length; i += stride) if (values[i] > 0 && Number.isFinite(values[i])) positives.push(values[i]);
  positives.sort((a, b) => a - b);
  const ceiling = positives.length ? positives[Math.min(positives.length - 1, Math.floor(positives.length * 0.99))] : 1;
  const rgba = new Uint8ClampedArray(values.length * 4);
  for (let i = 0; i < values.length; i++) {
    const t = Math.max(0, Math.min(1, values[i] / (ceiling || 1)));
    if (t <= 0) continue;
    const offset = i * 4;
    rgba[offset] = Math.round(30 + 225 * t);
    rgba[offset + 1] = Math.round(55 + 170 * (1 - Math.abs(t - 0.5) * 2));
    rgba[offset + 2] = Math.round(220 - 190 * t);
    rgba[offset + 3] = Math.round(opacity * Math.min(1, t * 2) * 255);
  }
  return rgba;
}
