import { useMemo, useState } from 'react';
import { Filter, Layers, MapPin, RotateCcw, ChevronRight, Link2 } from 'lucide-react';
import { analyticsMap } from '../api/client';
import { useApiData } from '../api/useApiData';
import { SourceBanner, EmptyState, LoadingRows } from '../components/DataState';
import { Badge, Reveal, confColor } from '../components/ui';

/**
 * Investigations — the geographic picture of the caseload, without a map.
 *
 * There used to be an outline of India here with markers plotted on it. It was
 * removed because the projection placed records in the wrong places, and a map
 * that puts a case in the wrong state is worse than no map: it is the one
 * component on the page a viewer will trust instantly and check least.
 *
 * What replaced it does the job the map was there for — where the caseload sits
 * and which records cross state lines — using counts and a record list that are
 * exactly as accurate as the database. Every filter narrows all of it.
 */
const KINDS = [
  { id: 'all', label: 'All' },
  { id: 'missing', label: 'Missing' },
  { id: 'unidentified', label: 'Unidentified' },
];

const ALL_STATES = 'All states';
const ALL_DISTRICTS = 'All districts';

/** API payload -> records and the candidate links between them. */
function adaptMap(body) {
  const rows = body?.points ?? [];
  const links = body?.links ?? [];

  // Each record carries the confidence of the strongest link touching it, so
  // the confidence filter acts on computed evidence rather than a placeholder.
  const best = new Map();
  for (const l of links) {
    for (const end of [l.from, l.to]) {
      best.set(end, Math.max(best.get(end) ?? 0, Math.round((l.confidence ?? 0) * 100)));
    }
  }

  return {
    records: rows.map((r) => ({
      id: r.case_number,
      name: r.name,
      city: r.city || '—',
      district: r.district || null,
      state: r.state || 'Not recorded',
      kind: r.kind,
      status: r.status,
      priority: r.priority,
      lastSeen: (r.last_seen_at || '').slice(0, 10),
      conf: best.get(r.case_number) ?? 0,
    })),
    links,
  };
}

export default function Geospatial({ go }) {
  const [kind, setKind] = useState('all');
  const [state, setState] = useState(ALL_STATES);
  const [district, setDistrict] = useState(ALL_DISTRICTS);
  const [minConf, setMinConf] = useState(0);
  const [from, setFrom] = useState('');
  const [to, setTo] = useState('');

  const { data, loading, error, live } = useApiData(
    (signal) => analyticsMap(signal).then(adaptMap),
    { records: [], links: [] },
    [],
  );
  const { records, links } = data;

  const states = useMemo(
    () => [ALL_STATES, ...[...new Set(records.map((r) => r.state))].filter(Boolean).sort()],
    [records],
  );

  // Districts narrow to the selected state, so the control cannot offer a
  // combination that returns nothing.
  const districts = useMemo(() => {
    const pool = state === ALL_STATES ? records : records.filter((r) => r.state === state);
    return [ALL_DISTRICTS, ...[...new Set(pool.map((r) => r.district))].filter(Boolean).sort()];
  }, [records, state]);

  const filtered = useMemo(() => records.filter((r) => {
    if (kind !== 'all' && r.kind !== kind) return false;
    if (state !== ALL_STATES && r.state !== state) return false;
    if (district !== ALL_DISTRICTS && r.district !== district) return false;
    if (r.conf < minConf) return false;
    if (from && (!r.lastSeen || r.lastSeen < from)) return false;
    if (to && (!r.lastSeen || r.lastSeen > to)) return false;
    return true;
  }), [records, kind, state, district, minConf, from, to]);

  const visible = useMemo(() => new Set(filtered.map((r) => r.id)), [filtered]);

  // Links where both ends survived the filters — a half-visible pair would
  // imply a connection to something the viewer cannot see.
  const crossings = useMemo(() => {
    const byId = Object.fromEntries(records.map((r) => [r.id, r]));
    return links
      .filter((l) => visible.has(l.from) && visible.has(l.to))
      .map((l) => ({ ...l, a: byId[l.from], b: byId[l.to] }))
      .filter((l) => l.a && l.b)
      .sort((x, y) => y.confidence - x.confidence);
  }, [links, records, visible]);

  const byState = useMemo(() => {
    const tally = new Map();
    for (const r of filtered) {
      const row = tally.get(r.state) ?? { total: 0, missing: 0, unidentified: 0 };
      row.total += 1;
      row[r.kind === 'missing' ? 'missing' : 'unidentified'] += 1;
      tally.set(r.state, row);
    }
    return [...tally.entries()].sort((a, b) => b[1].total - a[1].total);
  }, [filtered]);

  const peak = byState[0]?.[1].total || 1;
  const reset = () => {
    setKind('all'); setState(ALL_STATES); setDistrict(ALL_DISTRICTS);
    setMinConf(0); setFrom(''); setTo('');
  };
  const narrowed = kind !== 'all' || state !== ALL_STATES || district !== ALL_DISTRICTS
    || minConf > 0 || from || to;

  return (
    <div className="stack gap-24">
      <div className="row between wrap gap-16">
        <div>
          <span className="eyebrow hot">GEOGRAPHIC INTELLIGENCE</span>
          <h1 className="page-title mt-8">Investigations</h1>
          <p className="page-sub">
            Where the caseload sits, and which records the matching engine has
            associated across state lines.
          </p>
        </div>
        <SourceBanner live={live} loading={loading} error={error}
                      count={live ? records.length : null} noun="geolocated records" />
      </div>

      <div className="dash-split">
        <div className="stack gap-16">
          <div className="row between wrap gap-12">
            <span className="section-title">
              {filtered.length.toLocaleString('en-IN')} of {records.length.toLocaleString('en-IN')} records
            </span>
            {narrowed && (
              <button className="btn btn-sm btn-ghost" onClick={reset}>
                <RotateCcw size={12} strokeWidth={2.2} /> Clear filters
              </button>
            )}
          </div>

          {loading ? <LoadingRows rows={3} height={90} /> : (
            <>
              <div className="panel ticked panel-pad stack gap-13">
                <span className="section-title" style={{ fontSize: 12 }}>
                  <Layers size={12} strokeWidth={2} style={{ marginLeft: -2 }} /> Caseload by state
                </span>
                {byState.length === 0 ? (
                  <p style={{ fontSize: 12.5, color: 'var(--muted)', margin: 0 }}>
                    No records match these filters.
                  </p>
                ) : byState.slice(0, 12).map(([name, counts]) => (
                  <div key={name} className="stack gap-5">
                    <div className="row between" style={{ fontSize: 12.5 }}>
                      <span>{name}</span>
                      <span className="mono" style={{ fontSize: 11, color: 'var(--muted)' }}>
                        {counts.missing} missing · {counts.unidentified} unidentified
                      </span>
                    </div>
                    {/* alignSelf stretch, or the bars inherit zero height from
                        the flex row and the whole chart renders invisible. */}
                    <div className="row gap-2" style={{ height: 7, alignItems: 'stretch' }}>
                      {counts.missing > 0 && (
                        <i style={{
                          width: `${(counts.missing / peak) * 100}%`, background: '#35d6ff',
                          borderRadius: 3, display: 'block', alignSelf: 'stretch',
                          transition: 'width .3s',
                        }} />
                      )}
                      {counts.unidentified > 0 && (
                        <i style={{
                          width: `${(counts.unidentified / peak) * 100}%`, background: '#8b7dff',
                          borderRadius: 3, display: 'block', alignSelf: 'stretch',
                          transition: 'width .3s',
                        }} />
                      )}
                    </div>
                  </div>
                ))}
              </div>

              {crossings.length > 0 && (
                <Reveal>
                  <div className="panel ticked panel-pad stack gap-11">
                    <div className="row between wrap gap-10">
                      <span className="section-title" style={{ fontSize: 12 }}>
                        <Link2 size={12} strokeWidth={2} style={{ marginLeft: -2 }} /> Candidate links
                      </span>
                      <Badge tone="gray">{crossings.length} PAIR{crossings.length === 1 ? '' : 'S'}</Badge>
                    </div>
                    <p style={{ fontSize: 11.5, color: 'var(--dim)', margin: 0, lineHeight: 1.6 }}>
                      Pairs a matching run actually produced. Nothing here is drawn from
                      an assumed corridor.
                    </p>
                    {crossings.slice(0, 8).map((l) => (
                      <button key={`${l.from}-${l.to}`} className="row between wrap gap-10"
                              onClick={() => go('case', { id: l.from })}
                              style={{
                                padding: '9px 12px', borderRadius: 9, width: '100%',
                                border: '1px solid var(--line)', background: 'none',
                                cursor: 'pointer', textAlign: 'left',
                              }}>
                        <span className="row gap-8 wrap" style={{ fontSize: 12 }}>
                          <span className="mono" style={{ color: '#35d6ff' }}>{l.from}</span>
                          <span style={{ color: 'var(--dim)' }}>{l.a.state}</span>
                          <ChevronRight size={12} color="var(--faint)" />
                          <span className="mono" style={{ color: '#8b7dff' }}>{l.to}</span>
                          <span style={{ color: 'var(--dim)' }}>{l.b.state}</span>
                          {l.a.state !== l.b.state && <Badge tone="amber">CROSS-STATE</Badge>}
                        </span>
                        <span className="mono" style={{
                          fontSize: 11.5, color: confColor(Math.round(l.confidence * 100)),
                        }}>
                          {Math.round(l.confidence * 100)}%
                        </span>
                      </button>
                    ))}
                  </div>
                </Reveal>
              )}

              {filtered.length === 0 ? (
                <EmptyState title="No records match these filters"
                            hint="Widen the state, date range or confidence threshold." />
              ) : (
                <div className="panel ticked panel-pad stack gap-9">
                  <span className="section-title" style={{ fontSize: 12 }}>
                    <MapPin size={12} strokeWidth={2} style={{ marginLeft: -2 }} /> Records
                  </span>
                  {filtered.slice(0, 60).map((r) => {
                    const colour = r.kind === 'missing' ? '#35d6ff' : '#8b7dff';
                    return (
                      <button key={r.id} className="row between wrap gap-10"
                              onClick={() => go('case', { id: r.id })}
                              style={{
                                padding: '9px 12px', borderRadius: 9, width: '100%',
                                border: '1px solid var(--line)', background: 'none',
                                cursor: 'pointer', textAlign: 'left',
                              }}>
                        <span className="row gap-10 wrap" style={{ minWidth: 0 }}>
                          <i style={{
                            width: 7, height: 7, borderRadius: 99, background: colour,
                            boxShadow: `0 0 8px ${colour}`, display: 'block', flexShrink: 0,
                          }} />
                          <span className="mono" style={{ fontSize: 11.5, color: colour }}>{r.id}</span>
                          <span style={{ fontSize: 12, color: 'var(--muted)' }}>
                            {r.name || 'Name not recorded'} · {[r.city, r.state].filter(Boolean).join(', ')}
                          </span>
                        </span>
                        <span className="row gap-9">
                          {r.lastSeen && (
                            <span className="mono" style={{ fontSize: 10.5, color: 'var(--faint)' }}>
                              {r.lastSeen}
                            </span>
                          )}
                          {r.conf > 0 && (
                            <span className="mono" style={{ fontSize: 11, color: confColor(r.conf) }}>
                              {r.conf}%
                            </span>
                          )}
                        </span>
                      </button>
                    );
                  })}
                  {filtered.length > 60 && (
                    <span style={{ fontSize: 11.5, color: 'var(--dim)', paddingTop: 4 }}>
                      Showing the first 60. Narrow the filters to see the rest.
                    </span>
                  )}
                </div>
              )}
            </>
          )}
        </div>

        <aside className="stack gap-16 dash-rail">
          <div className="panel ticked panel-pad stack gap-16">
            <span className="section-title">
              <Filter size={12} strokeWidth={2} style={{ marginLeft: -2 }} /> Filters
            </span>

            <div className="field">
              <span className="label">Case type</span>
              <div className="seg">
                {KINDS.map((k) => (
                  <button key={k.id} data-on={kind === k.id} onClick={() => setKind(k.id)}>
                    {k.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="field">
              <span className="label">State</span>
              <select className="select" value={state}
                      onChange={(e) => { setState(e.target.value); setDistrict(ALL_DISTRICTS); }}>
                {states.map((s) => <option key={s}>{s}</option>)}
              </select>
            </div>

            <div className="field">
              <span className="label">District</span>
              <select className="select" value={district} disabled={districts.length <= 1}
                      onChange={(e) => setDistrict(e.target.value)}>
                {districts.map((d) => <option key={d}>{d}</option>)}
              </select>
              {districts.length <= 1 && (
                <span style={{ fontSize: 11, color: 'var(--faint)', marginTop: 5 }}>
                  No districts recorded on these records.
                </span>
              )}
            </div>

            <div className="field">
              <span className="label">Last seen between</span>
              <div className="row gap-10">
                <input className="input" type="date" value={from}
                       onChange={(e) => setFrom(e.target.value)} />
                <input className="input" type="date" value={to}
                       onChange={(e) => setTo(e.target.value)} />
              </div>
            </div>

            <div className="field">
              <div className="row between">
                <span className="label">Minimum match confidence</span>
                <span className="mono" style={{ fontSize: 11, color: 'var(--cyan)' }}>{minConf}%</span>
              </div>
              <input type="range" min="0" max="95" value={minConf}
                     onChange={(e) => setMinConf(+e.target.value)}
                     style={{ width: '100%', accentColor: '#35d6ff' }} />
              <span style={{ fontSize: 11, color: 'var(--faint)', marginTop: 5, lineHeight: 1.5 }}>
                Above zero this keeps only records a matching run has linked to
                another at that confidence.
              </span>
            </div>
          </div>

          <div className="panel panel-pad stack gap-10">
            <span className="section-title" style={{ fontSize: 12 }}>On the removed map</span>
            <p style={{ fontSize: 11.5, color: 'var(--dim)', lineHeight: 1.65, margin: 0 }}>
              This page previously drew an outline of India with markers on it. The
              projection placed records in the wrong locations, so it was removed
              rather than left in place looking authoritative. The counts and lists
              here are exactly as accurate as the database.
            </p>
          </div>
        </aside>
      </div>
    </div>
  );
}
