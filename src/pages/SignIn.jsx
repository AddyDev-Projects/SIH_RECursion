import { useState } from 'react';
import { ShieldCheck, Loader2, TriangleAlert, LogIn } from 'lucide-react';
import { useSession } from '../api/SessionContext';
import { useBackend } from '../api/BackendContext';

/**
 * Officer sign-in.
 *
 * Deliberately plain about one thing: the failure message never distinguishes
 * an unknown badge from a wrong password, because the server does not either.
 * Saying "no such badge" would let anyone enumerate which officers exist.
 */
export default function SignIn({ onDone, onSkip }) {
  const { signIn, authRequired } = useSession();
  const { online } = useBackend();

  const [badge, setBadge] = useState('');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  const submit = async (event) => {
    event.preventDefault();
    if (!badge.trim() || !password) return;
    setBusy(true);
    setError(null);
    try {
      await signIn(badge.trim(), password);
      setPassword('');
      onDone?.();
    } catch (err) {
      setError(err.status === 401
        ? 'Badge number or password is incorrect.'
        : err.message || 'Sign-in could not be completed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack gap-20" style={{ maxWidth: 430, margin: '8vh auto' }}>
      <div className="stack gap-8" style={{ textAlign: 'center' }}>
        <span className="row gap-9" style={{ justifyContent: 'center' }}>
          <ShieldCheck size={17} strokeWidth={2.2} color="var(--cyan)" />
          <span className="eyebrow hot">CASE//INTEL</span>
        </span>
        <h1 className="page-title" style={{ fontSize: 25 }}>Officer sign-in</h1>
        <p className="page-sub">
          Decisions recorded in this system are attributed to the account that made them.
        </p>
      </div>

      {!online && (
        <div className="row gap-10" style={{
          padding: '11px 14px', borderRadius: 10,
          border: '1px solid rgba(255,177,86,.26)', background: 'rgba(255,177,86,.06)',
        }}>
          <TriangleAlert size={15} strokeWidth={2} color="#ffb156" style={{ flexShrink: 0 }} />
          <span style={{ fontSize: 12.5, color: 'var(--text-2)' }}>
            The service is not reachable, so sign-in is unavailable. Start the API,
            or continue to view the offline demonstration data.
          </span>
        </div>
      )}

      <form className="panel ticked panel-pad stack gap-16" onSubmit={submit}>
        <div className="field">
          <span className="label">Badge number</span>
          <input className="input mono" value={badge} autoFocus autoComplete="username"
                 placeholder="KA-INSP-4471" disabled={!online || busy}
                 onChange={(e) => setBadge(e.target.value)} />
        </div>

        <div className="field">
          <span className="label">Password</span>
          <input className="input" type="password" value={password}
                 autoComplete="current-password" disabled={!online || busy}
                 onChange={(e) => setPassword(e.target.value)} />
        </div>

        {error && (
          <div className="row gap-9" style={{
            padding: '10px 12px', borderRadius: 9,
            border: '1px solid rgba(255,95,112,.3)', background: 'var(--red-dim)',
            fontSize: 12.5,
          }}>
            <TriangleAlert size={14} strokeWidth={2} color="#ff8e9b" style={{ flexShrink: 0 }} />
            <span>{error}</span>
          </div>
        )}

        <button className="btn btn-primary" type="submit"
                disabled={!online || busy || !badge.trim() || !password}>
          {busy ? <><Loader2 size={14} className="spin" /> Signing in</>
                : <><LogIn size={14} strokeWidth={2.2} /> Sign in</>}
        </button>

        {!authRequired && (
          <button className="btn btn-sm btn-ghost" type="button" onClick={onSkip}>
            Continue without signing in
          </button>
        )}
      </form>

      <p style={{ fontSize: 11.5, color: 'var(--dim)', lineHeight: 1.65, textAlign: 'center' }}>
        No account yet? Create one on the server with{' '}
        <span className="mono" style={{ fontSize: 11 }}>python scripts/create_officer.py</span>.
        If the officer table was empty at startup, the API log printed a badge and a
        one-time password.
      </p>
    </div>
  );
}
