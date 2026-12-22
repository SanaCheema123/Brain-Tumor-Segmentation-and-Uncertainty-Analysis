import { useEffect, useRef } from 'react';
import type { NiftiVolume, Orientation } from '../../types/imaging';
import { extractSlice, segmentationPixels } from '../../utils/sliceUtils';

export function SegmentationOverlay({ volume, orientation, slice, opacity }: { volume: NiftiVolume; orientation: Orientation; slice: number; opacity: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const target = canvas.current;
    if (!target) return;
    const image = extractSlice(volume, orientation, slice);
    target.width = image.width; target.height = image.height;
    const context = target.getContext('2d');
    if (!context) return;
    const pixels = context.createImageData(image.width, image.height);
    pixels.data.set(segmentationPixels(image.values, opacity));
    context.putImageData(pixels, 0, 0);
  }, [volume, orientation, slice, opacity]);
  return <canvas ref={canvas} className="mri-layer" aria-label="Tumor segmentation overlay" />;
}
