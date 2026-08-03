import { useState } from "react";
import { askQuestion } from "../api/documindApi";

function ChatBox({ onAnswer, selectedDocument }) {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [citationValidation, setCitationValidation] = useState(null);

  async function handleSubmit(event) {
    event.preventDefault();
    const trimmedQuestion = question.trim();

    if (!trimmedQuestion) {
      setError("Enter a question first.");
      return;
    }

    if (!selectedDocument) {
      setError("Upload a PDF before asking a question.");
      return;
    }

    setLoading(true);
    setError("");
    setAnswer("");
    setCitationValidation(null);
    onAnswer([]);

    try {
      const data = await askQuestion(
        trimmedQuestion,
        selectedDocument.document_id,
      );
      setAnswer(data.answer);
      setCitationValidation(data.citation_validation || null);
      onAnswer(data.sources || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-5">
        <p className="mb-1 text-sm font-medium text-blue-700">Step 2</p>
        <h2 className="text-xl font-semibold text-slate-900">Ask your document</h2>
        <p className="mt-1 text-sm text-slate-500">
          Ask a clear question and DocuMind will search the uploaded content.
        </p>
      </div>

      <form onSubmit={handleSubmit}>
        <label htmlFor="question" className="mb-2 block text-sm font-medium text-slate-700">
          Your question
        </label>
        <div className="flex flex-col gap-3 sm:flex-row">
          <input
            id="question"
            type="text"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="What are the main points in this document?"
            disabled={loading || !selectedDocument}
            className="min-w-0 flex-1 rounded-xl border border-slate-300 px-4 py-3 text-sm placeholder:text-slate-400 disabled:bg-slate-100"
          />
          <button
            type="submit"
            disabled={loading || !selectedDocument}
            className="rounded-xl bg-navy px-6 py-3 text-sm font-semibold text-white transition hover:bg-blue-950 disabled:cursor-not-allowed disabled:bg-slate-400"
          >
            {loading ? "Thinking..." : "Ask question"}
          </button>
        </div>
      </form>

      {error && (
        <p className="mt-4 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">
          {error}
        </p>
      )}

      <div className="mt-6 border-t border-slate-100 pt-6">
        <h3 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-500">
          Answer
        </h3>
        {loading ? (
          <div className="space-y-3 animate-pulse">
            <div className="h-3 rounded bg-slate-200" />
            <div className="h-3 w-5/6 rounded bg-slate-200" />
            <div className="h-3 w-2/3 rounded bg-slate-200" />
          </div>
        ) : answer ? (
          <div>
            <p className="whitespace-pre-wrap leading-7 text-slate-700">{answer}</p>
            {citationValidation && (
              <p className={`mt-3 text-sm font-medium ${
                citationValidation.valid ? "text-emerald-700" : "text-amber-700"
              }`}>
                {citationValidation.valid
                  ? `Citations validated: ${citationValidation.cited_tags.join(", ") || "safe abstention"}`
                  : `Answer rejected: ${citationValidation.invalid_tags.length} invalid citation(s), ${citationValidation.uncited_claims.length} uncited claim(s).`}
              </p>
            )}
          </div>
        ) : (
          <p className="text-sm text-slate-400">Your answer will appear here.</p>
        )}
      </div>
    </section>
  );
}

export default ChatBox;
