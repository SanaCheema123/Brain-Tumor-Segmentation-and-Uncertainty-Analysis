import type { AnalysisHistoryEntry, ResultMetadata } from '../types/imaging';

const API_BASE = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');

function resolveApiUrl(path: string) {
  if (!path.startsWith('/') || path.startsWith('//')) throw new Error('The result service returned an invalid artifact URL.');
  return `${API_BASE}${path}`;
}

export async function fetchResultMetadata(resultId: string, signal?: AbortSignal): Promise<ResultMetadata> {
  if (!/^[0-9a-f]{12}$/.test(resultId)) throw new Error('This result ID is invalid. Start a new analysis to continue.');
  const response = await fetch(`${API_BASE}/results/${resultId}`, { signal, cache: 'no-store' });
  if (response.status === 404) throw new Error('This result is unavailable or has expired. Start a new analysis to continue.');
  if (!response.ok) throw new Error('Result details could not be loaded. Please try again.');
  return await response.json() as ResultMetadata;
}

export async function fetchAnalysisHistory(signal?: AbortSignal): Promise<AnalysisHistoryEntry[]> {
  const response = await fetch(`${API_BASE}/results-history`, { signal, cache: 'no-store' });
  if (!response.ok) throw new Error('Analysis history could not be loaded. Please try again.');
  const body = await response.json() as { results?: AnalysisHistoryEntry[] };
  return Array.isArray(body.results) ? body.results : [];
}

export async function fetchArtifact(url: string, signal?: AbortSignal): Promise<ArrayBuffer> {
  const response = await fetch(resolveApiUrl(url), { signal, cache: 'no-store' });
  if (response.status === 404) throw new Error('A required image file is missing from this result.');
  if (!response.ok) throw new Error('An image file could not be loaded. Please try again.');
  return response.arrayBuffer();
}
