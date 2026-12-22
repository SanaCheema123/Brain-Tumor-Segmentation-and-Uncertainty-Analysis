import type { Modality } from '../../types/imaging';
const options: { key: Modality; label: string }[] = [{ key: 't1n', label: 'T1 Native' }, { key: 't1c', label: 'T1 Contrast' }, { key: 't2w', label: 'T2 Weighted' }, { key: 't2f', label: 'T2 FLAIR' }];
export function ModalitySelector({ value, onChange }: { value: Modality; onChange: (value: Modality) => void }) {
  return <label className="viewer-field">MRI modality<select value={value} onChange={event => onChange(event.target.value as Modality)}>{options.map(option => <option key={option.key} value={option.key}>{option.label}</option>)}</select></label>;
}
