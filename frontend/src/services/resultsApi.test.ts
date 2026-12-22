import { afterEach, describe, expect, it, vi } from 'vitest';
import { fetchAnalysisHistory, fetchArtifact, fetchResultMetadata } from './resultsApi';

afterEach(() => vi.unstubAllGlobals());

describe('saved analysis history', () => {
  it('loads real history entries from the backend', async () => {
    const results = [{ result_id: '228ddaff150b', model: 'mc_dropout', original_shape: [8, 9, 10], artifacts: { segmentation: true, entropy: false }, mc_samples: 20, created_at: '2026-12-22T10:00:00+00:00' }];
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ results }), { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(fetchAnalysisHistory()).resolves.toEqual(results);
    expect(fetchMock.mock.calls[0][0]).toContain('/results-history');
  });

  it('reopens a selected saved result through its validated metadata and artifacts', async () => {
    const metadata = { result_id: '4fe62b7b13bb', model: 'baseline', original_shape: [8, 9, 10], segmentation_shape: [8, 9, 10], modalities: ['t1n'], artifacts: { t1n: true, segmentation: true }, urls: { t1n: '/results/4fe62b7b13bb/files/t1n.nii.gz', segmentation: '/results/4fe62b7b13bb/files/segmentation.nii.gz' } };
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify(metadata), { status: 200 }))
      .mockResolvedValueOnce(new Response(new Uint8Array([1, 2, 3]), { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);

    const details = await fetchResultMetadata('4fe62b7b13bb');
    const savedMri = await fetchArtifact(details.urls.t1n);

    expect(details.result_id).toBe('4fe62b7b13bb');
    expect(new Uint8Array(savedMri)).toEqual(new Uint8Array([1, 2, 3]));
    expect(fetchMock.mock.calls.map(call => String(call[0]))).toEqual(expect.arrayContaining([
      expect.stringContaining('/results/4fe62b7b13bb'),
      expect.stringContaining('/results/4fe62b7b13bb/files/t1n.nii.gz'),
    ]));
  });
});
