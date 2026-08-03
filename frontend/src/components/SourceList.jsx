function SourceList({ sources }) {
  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 flex items-center justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">Sources</h2>
          <p className="mt-1 text-sm text-slate-500">Document passages used for the answer.</p>
        </div>
        <span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600">
          {sources.length} found
        </span>
      </div>

      {sources.length === 0 ? (
        <p className="rounded-xl bg-slate-50 p-4 text-sm text-slate-400">
          Sources will appear after you ask a question.
        </p>
      ) : (
        <div className="space-y-3">
          {sources.map((source, index) => (
            <article
              key={`${source.document_id}-${source.chunk_index}-${index}`}
              className="rounded-xl border border-slate-200 p-4"
            >
              <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
                <span className="rounded bg-slate-900 px-2 py-1 font-semibold text-white">
                  [{source.source_tag}]
                </span>
                <span className="font-semibold text-slate-700">{source.file_name}</span>
                <span className="rounded-full bg-blue-50 px-2 py-1 text-blue-700">
                  Page {source.page_number}
                </span>
                <span className="text-slate-400">
                  RRF: {Number(source.rrf_score).toFixed(4)}
                </span>
                {source.vector_rank && (
                  <span className="text-slate-400">Vector #{source.vector_rank}</span>
                )}
                {source.bm25_rank && (
                  <span className="text-slate-400">BM25 #{source.bm25_rank}</span>
                )}
                {source.reranker_rank ? (
                  <span className="font-medium text-emerald-700">
                    Reranker #{source.reranker_rank} ({Number(source.reranker_score).toFixed(3)})
                  </span>
                ) : (
                  <span className="font-medium text-amber-700">Hybrid fallback</span>
                )}
              </div>
              <p className="text-sm leading-6 text-slate-600">{source.chunk_text}</p>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}

export default SourceList;
