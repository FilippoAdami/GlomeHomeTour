import { useEffect, useState } from 'react';
import { useParams } from 'react-router-dom';
import { ThreeViewer } from '../components/ThreeViewer';
import { api, API_BASE } from '../lib/api';

export default function MobileViewerPage() {
  const { propertyId = '' } = useParams();
  const [assets, setAssets] = useState<{ mesh: string; splat: string } | null>(null);

  useEffect(() => {
    let cancelled = false;
    let timer: number;

    const check = async () => {
      try {
        const prop = await api.getPublicProperty(propertyId).catch(() => api.getTour(propertyId));
        if (!cancelled && prop && (prop.meshUrl || prop.splatUrl)) {
          const mesh = prop.meshUrl
            ? (prop.meshUrl.startsWith('http') ? prop.meshUrl : `${API_BASE}${prop.meshUrl}`)
            : '';
          const splat = prop.splatUrl
            ? (prop.splatUrl.startsWith('http') ? prop.splatUrl : `${API_BASE}${prop.splatUrl}`)
            : '';
          setAssets({ mesh, splat });
          return;
        }
      } catch {
        // Fallback to static check
      }

      const base = `${API_BASE}/static/outputs/${encodeURIComponent(propertyId)}`;
      try {
        const [obj, meshPly, splat] = await Promise.all([
          fetch(`${base}/mesh_web.obj`, { method: 'HEAD' }),
          fetch(`${base}/mesh.ply`, { method: 'HEAD' }),
          fetch(`${base}/splat.ply`, { method: 'HEAD' }),
        ]);
        const meshUrl = obj.ok ? `${base}/mesh_web.obj` : meshPly.ok ? `${base}/mesh.ply` : null;
        if (!cancelled && meshUrl && splat.ok) {
          setAssets({ mesh: meshUrl, splat: `${base}/splat.ply` });
          return;
        }
      } catch {}

      if (!cancelled) timer = window.setTimeout(check, 3000);
    };

    void check();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [propertyId]);

  if (!assets) {
    return (
      <main className="flex h-screen items-center justify-center bg-slate-950 text-white">
        <p>Preparing your mesh and Gaussian splat…</p>
      </main>
    );
  }
  return (
    <main className="h-screen w-screen bg-slate-950">
      <ThreeViewer meshUrl={assets.mesh} splatUrl={assets.splat} initialMode="splat" />
    </main>
  );
}

