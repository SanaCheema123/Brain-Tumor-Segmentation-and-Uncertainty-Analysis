export function SliceSlider({ index, count, onChange }: { index: number; count: number; onChange: (value: number) => void }) {
  return <label className="slice-control"><span>Slice <b>{index + 1}</b> / {count}</span><input type="range" min={0} max={Math.max(0, count - 1)} value={Math.min(index, Math.max(0, count - 1))} onChange={event => onChange(Number(event.target.value))} disabled={count < 1} /></label>;
}
