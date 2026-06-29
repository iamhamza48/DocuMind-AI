import { useEffect, useState } from "react";
import { getVectorDbStats } from "../api/documindApi";

function StatsBox({ refreshKey }) {
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let ignore = false;

    async function loadStats() {
      setLoading(true);
      setError("");

      try {
        const data = await getVectorDbStats();
        if (!ignore) setStats(data);
      } catch (err) {
        if (!ignore) setError(err.message);
      } finally {
        if (!ignore) setLoading(false);
      }
    }

    loadStats();
    return () => {
      ignore = true;
    };
  }, [refreshKey]);

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-4 flex items-center justify-between">
        <h2 className="font-semibold text-slate-900">Vector database</h2>
        <span className="rounded-full bg-emerald-50 px-2.5 py-1 text-xs font-medium text-emerald-700">
          {loading ? "Checking" : error ? "Unavailable" : "Connected"}
        </span>
      </div>

      {loading && <p className="text-sm text-slate-500">Loading statistics...</p>}

      {error && <p className="text-sm text-red-600">{error}</p>}

      {stats && !loading && !error && (
        <div className="space-y-3 text-sm">
          <div className="flex items-center justify-between gap-4">
            <span className="text-slate-500">Collection</span>
            <span className="truncate font-medium text-slate-800">
              {stats.collection_name}
            </span>
          </div>
          <div className="flex items-center justify-between gap-4">
            <span className="text-slate-500">Stored vectors</span>
            <span className="text-lg font-semibold text-blue-700">
              {stats.total_vectors.toLocaleString()}
            </span>
          </div>
        </div>
      )}
    </section>
  );
}

export default StatsBox;
