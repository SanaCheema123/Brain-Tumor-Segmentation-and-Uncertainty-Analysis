import { useEffect, useRef, useState, type PointerEvent } from 'react';
import type { NiftiVolume, Orientation } from '../../types/imaging';
import { extractSlice, intensityPixels } from '../../utils/sliceUtils';
import { SegmentationOverlay } from './SegmentationOverlay';
import { UncertaintyOverlay } from './UncertaintyOverlay';

export function MRIViewport({ mri, segmentation, uncertainty, orientation, slice, showSegmentation, showUncertainty, segmentationOpacity, uncertaintyOpacity, level, windowWidth }: { mri: NiftiVolume; segmentation: NiftiVolume | null; uncertainty: NiftiVolume | null; orientation: Orientation; slice: number; showSegmentation: boolean; showUncertainty: boolean; segmentationOpacity: number; uncertaintyOpacity: number; level: number; windowWidth: number }) {
  const base = useRef<HTMLCanvasElement>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const drag = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);
  useEffect(() => {
    const canvas = base.current;
    if (!canvas) return;
    const image = extractSlice(mri, orientation, slice);
    canvas.width = image.width; canvas.height = image.height;
    const context = canvas.getContext('2d');
    if (!context) return;
    const pixels = context.createImageData(image.width, image.height);
    pixels.data.set(intensityPixels(image.values, level - windowWidth / 2, level + windowWidth / 2));
    context.putImageData(pixels, 0, 0);
  }, [mri, orientation, slice, level, windowWidth]);
  const pointerDown = (event: PointerEvent<HTMLDivElement>) => { event.currentTarget.setPointerCapture(event.pointerId); drag.current = { x: event.clientX, y: event.clientY, panX: pan.x, panY: pan.y }; };
  const pointerMove = (event: PointerEvent<HTMLDivElement>) => { if (drag.current) setPan({ x: drag.current.panX + event.clientX - drag.current.x, y: drag.current.panY + event.clientY - drag.current.y }); };
  return <div className="mri-viewport" onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={() => { drag.current = null; }} onPointerCancel={() => { drag.current = null; }} onWheel={event => setZoom(value => Math.max(0.5, Math.min(4, value * (event.deltaY < 0 ? 1.1 : 0.9))))}>
    <div className="mri-canvas-stack" style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }}><canvas ref={base} className="mri-layer" aria-label={`${orientation} MRI slice`} />{showSegmentation && segmentation && <SegmentationOverlay volume={segmentation} orientation={orientation} slice={slice} opacity={segmentationOpacity} />}{showUncertainty && uncertainty && <UncertaintyOverlay volume={uncertainty} orientation={orientation} slice={slice} opacity={uncertaintyOpacity} />}</div>
    <span className="viewport-hint">Drag to pan · Scroll to zoom · {Math.round(zoom * 100)}%</span>
  </div>;
}
