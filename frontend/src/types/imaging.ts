export type Modality = 't1n' | 't1c' | 't2w' | 't2f';
export type Orientation = 'axial' | 'coronal' | 'sagittal';
export type UncertaintyKind = 'variance' | 'entropy' | 'mutual_information';

export interface NiftiVolume {
  data: Float32Array;
  dims: [number, number, number];
  spacing: [number, number, number];
  affine: number[][];
  min: number;
  max: number;
}

export interface ResultMetadata {
  result_id: string;
  model: 'baseline' | 'mc_dropout';
  original_shape: number[];
  segmentation_shape: number[];
  modalities: Modality[];
  artifacts: Record<string, boolean>;
  urls: Record<string, string>;
}

export interface PredictionResult {
  result_id?: string;
  model?: 'baseline' | 'mc_dropout';
}

export interface AnalysisHistoryEntry extends PredictionResult {
  result_id: string;
  model: 'baseline' | 'mc_dropout';
  original_shape: number[];
  artifacts: Record<string, boolean>;
  mc_samples: number | null;
  created_at: string;
}
