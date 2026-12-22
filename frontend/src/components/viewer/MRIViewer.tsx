import { useEffect, useMemo, useState } from 'react';
import { Activity, Layers3, RotateCcw, ScanLine, ShieldAlert } from 'lucide-react';
import { fetchArtifact, fetchResultMetadata } from '../../services/resultsApi';
import { parseNifti } from '../../services/niftiService';
import type { Modality, NiftiVolume, Orientation, PredictionResult, ResultMetadata, UncertaintyKind } from '../../types/imaging';
import { assertSameGrid, displayRange, sliceCount } from '../../utils/sliceUtils';
import { MRIViewport } from './MRIViewport';
import { ViewerToolbar } from './ViewerToolbar';
import './viewer.css';

const modalityLabels: Record<Modality, string> = { t1n: 'T1 Native', t1c: 'T1 Contrast', t2w: 'T2 Weighted', t2f: 'T2 FLAIR' };
const uncertaintyLabels: Record<UncertaintyKind, string> = { entropy: 'Predictive entropy', variance: 'Predictive variance', mutual_information: 'Mutual information' };

export function MRIViewer({ result, onStart }: { result: PredictionResult; onStart: () => void }) {
  const [metadata, setMetadata] = useState<ResultMetadata | null>(null);
  const [volumes, setVolumes] = useState<Partial<Record<string, NiftiVolume>>>({});
  const [modality, setModality] = useState<Modality>('t1n');
  const [orientation, setOrientation] = useState<Orientation>('axial');
  const [slice, setSlice] = useState(0);
  const [segmentationVisible, setSegmentationVisible] = useState(true);
  const [segmentationOpacity, setSegmentationOpacity] = useState(0.55);
  const [uncertaintyVisible, setUncertaintyVisible] = useState(false);
  const [uncertaintyOpacity, setUncertaintyOpacity] = useState(0.55);
  const [uncertaintyKind, setUncertaintyKind] = useState<UncertaintyKind>('entropy');
  const [level, setLevel] = useState(0);
  const [windowWidth, setWindowWidth] = useState(1);
  const [loading, setLoading] = useState(true);
  const [loadingModality, setLoadingModality] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!result.result_id) { setError('This result is missing its ID. Start a new analysis to continue.'); setLoading(false); return; }
    const controller = new AbortController();
    setLoading(true); setError(''); setMetadata(null); setVolumes({});
    fetchResultMetadata(result.result_id, controller.signal).then(async details => {
      if (!details.urls.t1n || !details.urls.segmentation) throw new Error('This result is missing its original MRI or segmentation file.');
      const [mriBuffer, segmentationBuffer] = await Promise.all([fetchArtifact(details.urls.t1n, controller.signal), fetchArtifact(details.urls.segmentation, controller.signal)]);
      const mri = parseNifti(mriBuffer), segmentation = parseNifti(segmentationBuffer);
      assertSameGrid(mri, segmentation, 'Segmentation');
      if (details.original_shape.some((dimension, index) => dimension !== mri.dims[index])) throw new Error('Result dimensions do not match the original MRI file.');
      setMetadata(details); setVolumes({ t1n: mri, segmentation });
      const range = displayRange(mri); setLevel(range.level); setWindowWidth(range.width); setSlice(Math.floor(sliceCount(mri, 'axial') / 2));
    }).catch(caught => { if (!controller.signal.aborted) setError(caught instanceof Error ? caught.message : 'Result images could not be loaded.'); }).finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [result.result_id]);

  useEffect(() => {
    if (!metadata || volumes[modality] || !metadata.urls[modality]) return;
    const controller = new AbortController();
    setLoadingModality(true); setError('');
    fetchArtifact(metadata.urls[modality], controller.signal).then(buffer => {
      const volume = parseNifti(buffer);
      const reference = volumes.t1n;
      if (reference) assertSameGrid(reference, volume, modalityLabels[modality]);
      setVolumes(current => ({ ...current, [modality]: volume }));
    }).catch(caught => { if (!controller.signal.aborted) setError(caught instanceof Error ? caught.message : 'MRI modality could not be loaded.'); }).finally(() => { if (!controller.signal.aborted) setLoadingModality(false); });
    return () => controller.abort();
  }, [metadata, modality, volumes]);

  useEffect(() => {
    if (!uncertaintyVisible || !metadata || !metadata.artifacts[uncertaintyKind] || volumes[uncertaintyKind]) return;
    const controller = new AbortController();
    const url = metadata.urls[uncertaintyKind];
    if (!url) { setError(`${uncertaintyLabels[uncertaintyKind]} is unavailable for this result.`); return; }
    setLoadingModality(true); setError('');
    fetchArtifact(url, controller.signal).then(buffer => {
      const volume = parseNifti(buffer);
      const reference = volumes.t1n;
      if (reference) assertSameGrid(reference, volume, uncertaintyLabels[uncertaintyKind]);
      setVolumes(current => ({ ...current, [uncertaintyKind]: volume }));
    }).catch(caught => { if (!controller.signal.aborted) setError(caught instanceof Error ? caught.message : 'Uncertainty map could not be loaded.'); }).finally(() => { if (!controller.signal.aborted) setLoadingModality(false); });
    return () => controller.abort();
  }, [uncertaintyVisible, uncertaintyKind, metadata, volumes]);

  const mri = volumes[modality];
  const segmentation = volumes.segmentation || null;
  const uncertainty = volumes[uncertaintyKind] || null;
  const availableUncertainty = (Object.keys(uncertaintyLabels) as UncertaintyKind[]).filter(kind => metadata?.artifacts[kind] && metadata.urls[kind]);
  const count = useMemo(() => mri ? sliceCount(mri, orientation) : 0, [mri, orientation]);
  useEffect(() => setSlice(current => Math.min(current, Math.max(0, count - 1))), [count]);
  const reset = () => { setOrientation('axial'); setSlice(mri ? Math.floor(sliceCount(mri, 'axial') / 2) : 0); setSegmentationVisible(true); setSegmentationOpacity(0.55); setUncertaintyVisible(false); setUncertaintyOpacity(0.55); if (mri) { const range = displayRange(mri); setLevel(range.level); setWindowWidth(range.width); } };

  if (loading) return <div className="viewer-message"><span className="spinner"/><h3>Loading NIfTI result</h3><p>Reading the original MRI and matching segmentation volume.</p></div>;
  if (error && !mri) return <div className="viewer-message viewer-error"><ShieldAlert size={24}/><h3>Result unavailable</h3><p>{error}</p><button className="primary-button" onClick={onStart}>Start a new analysis</button></div>;
  if (!metadata || !mri) return null;
  return <section className="mri-viewer panel">
    <div className="viewer-heading"><div><span className="eyebrow">NIFTI VOLUME VIEWER</span><h2><ScanLine size={17}/> Study {metadata.result_id}</h2><p>{modalityLabels[modality]} · {metadata.model === 'mc_dropout' ? 'MC Dropout' : 'Baseline 3D U-Net'} · {mri.dims.join(' × ')} voxels · {mri.spacing.map(value => value.toFixed(2)).join(' × ')} mm</p></div><button className="icon-button bordered" onClick={reset} aria-label="Reset viewer"><RotateCcw size={16}/></button></div>
    {error && <div className="viewer-inline-error"><ShieldAlert size={15}/>{error}</div>}
    <ViewerToolbar modality={modality} setModality={value => { setModality(value); setSlice(0); }} orientation={orientation} setOrientation={setOrientation} slice={slice} sliceCount={count} setSlice={setSlice} level={level} setLevel={setLevel} windowWidth={windowWidth} setWindowWidth={setWindowWidth}/>
    {loadingModality ? <div className="viewer-loading"><span className="spinner"/> Loading image layer…</div> : <MRIViewport mri={mri} segmentation={segmentation} uncertainty={uncertainty} orientation={orientation} slice={slice} showSegmentation={segmentationVisible} showUncertainty={uncertaintyVisible} segmentationOpacity={segmentationOpacity} uncertaintyOpacity={uncertaintyOpacity} level={level} windowWidth={windowWidth}/>}
    <div className="viewer-layers"><section className="viewer-layer-control"><header><label><input type="checkbox" checked={segmentationVisible} onChange={event => setSegmentationVisible(event.target.checked)}/><Layers3 size={15}/> Segmentation</label><span>Aligned labels</span></header><label className="opacity-control">Opacity <input type="range" min="0" max="1" step="0.05" value={segmentationOpacity} onChange={event => setSegmentationOpacity(Number(event.target.value))}/></label><div className="viewer-legend"><span><i className="swatch-one"/>Class 1 · NCR / NET</span><span><i className="swatch-two"/>Class 2 · Edema</span><span><i className="swatch-three"/>Class 3 · Enhancing tumor</span></div></section>
      <section className={`viewer-layer-control ${availableUncertainty.length === 0 ? 'layer-disabled' : ''}`}><header><label><input type="checkbox" checked={uncertaintyVisible} disabled={availableUncertainty.length === 0} onChange={event => setUncertaintyVisible(event.target.checked)}/><Activity size={15}/> Uncertainty heatmap</label><span>{availableUncertainty.length ? 'MC Dropout' : metadata.model === 'baseline' ? 'Unavailable for baseline' : 'Maps unavailable'}</span></header>{availableUncertainty.length ? <><label className="viewer-field">Map<select value={availableUncertainty.includes(uncertaintyKind) ? uncertaintyKind : availableUncertainty[0]} onChange={event => setUncertaintyKind(event.target.value as UncertaintyKind)}>{availableUncertainty.map(key => <option key={key} value={key}>{uncertaintyLabels[key]}</option>)}</select></label><label className="opacity-control">Opacity <input type="range" min="0" max="1" step="0.05" value={uncertaintyOpacity} onChange={event => setUncertaintyOpacity(Number(event.target.value))}/></label><div className="heatmap-legend"><span>Lower</span><i/><span>Higher</span></div></> : <p className="unavailable-copy">{metadata.model === 'mc_dropout' ? 'No uncertainty maps are available for this saved result.' : 'Uncertainty maps are generated only by MC Dropout inference.'}</p>}</section></div>
    <p className="orientation-note">Orientation: RAS+ world axes, with screen right = +R, screen up = +A (axial) or +S (coronal/sagittal). Matching affine metadata is required for every overlay.</p>
  </section>;
}
