import { useState, useCallback, useEffect } from 'react';
import { BackendProvider } from './api/BackendContext';
import { SessionProvider, useSession } from './api/SessionContext';
import Backdrop from './components/Backdrop';
import TopNav from './components/TopNav';
import Landing from './pages/Landing';
import Dashboard from './pages/Dashboard';
import Cases from './pages/Cases';
import NewCase from './pages/NewCase';
import MatchIntelligence from './pages/MatchIntelligence';
import Comparison from './pages/Comparison';
import CaseDetail from './pages/CaseDetail';
import Geospatial from './pages/Geospatial';
import Analytics from './pages/Analytics';
import SignIn from './pages/SignIn';

function Shell() {
  const [route, setRoute] = useState('landing');
  const [params, setParams] = useState({});

  const go = useCallback((r, p = {}) => {
    setRoute(r);
    setParams(p);
    window.scrollTo({ top: 0, behavior: 'instant' in window ? 'instant' : 'auto' });
  }, []);

  useEffect(() => {
    document.title = route === 'landing'
      ? 'CASE//INTEL — Case Intelligence'
      : `CASE//INTEL — ${route.charAt(0).toUpperCase() + route.slice(1)}`;
  }, [route]);

  const { officer, authRequired, loading } = useSession();

  if (route === 'landing') {
    return (<><Backdrop /><Landing go={go} /></>);
  }

  // When the deployment requires sign-in, no screen renders without it. The
  // check is a convenience for the interface — the server enforces it too, and
  // a client-side gate alone would be decoration.
  if (authRequired && !officer && !loading) {
    return (
      <>
        <Backdrop />
        <div className="app">
          <main className="shell page-enter">
            <SignIn onDone={() => go('dashboard')} />
          </main>
        </div>
      </>
    );
  }

  const pages = {
    dashboard: <Dashboard go={go} />,
    cases: <Cases go={go} />,
    newcase: <NewCase go={go} params={params} />,
    match: <MatchIntelligence go={go} params={params} />,
    compare: <Comparison go={go} params={params} />,
    case: <CaseDetail go={go} params={params} />,
    geo: <Geospatial go={go} />,
    analytics: <Analytics go={go} />,
    signin: <SignIn onDone={() => go('dashboard')} onSkip={() => go('dashboard')} />,
  };

  return (
    <>
      <Backdrop />
      <div className="app">
        <TopNav route={route} go={go} />
        <main key={route + (params.id || '')} className="shell page-enter">
          {pages[route] || pages.dashboard}
        </main>
      </div>
    </>
  );
}

export default function App() {
  return (
    <BackendProvider>
      <SessionProvider>
        <Shell />
      </SessionProvider>
    </BackendProvider>
  );
}
