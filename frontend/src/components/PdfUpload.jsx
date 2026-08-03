import { useRef, useState } from "react";
import { uploadPdf } from "../api/documindApi";

function PdfUpload({ onUploadComplete }) {
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function chooseFile(event) {
    const selectedFile = event.target.files[0];
    setResult(null);
    setError("");

    if (!selectedFile) {
      setFile(null);
      return;
    }

    if (selectedFile.type !== "application/pdf") {
      setFile(null);
      setError("Please choose a PDF file.");
      event.target.value = "";
      return;
    }

    setFile(selectedFile);
  }

  async function handleUpload() {
    if (!file) {
      setError("Choose a PDF before uploading.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const data = await uploadPdf(file);
      setResult(data);
      setFile(null);
      inputRef.current.value = "";
      // The parent needs the generated document ID so chat requests can be
      // scoped to this upload instead of relying on backend global state.
      onUploadComplete(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-5">
        <p className="mb-1 text-sm font-medium text-blue-700">Step 1</p>
        <h2 className="text-xl font-semibold text-slate-900">Upload a PDF</h2>
        <p className="mt-1 text-sm text-slate-500">
          Add a document to make its content searchable.
        </p>
      </div>

      <label className="block cursor-pointer rounded-xl border-2 border-dashed border-slate-300 bg-slate-50 p-6 text-center transition hover:border-blue-400 hover:bg-blue-50/40">
        <input
          ref={inputRef}
          className="sr-only"
          type="file"
          accept="application/pdf,.pdf"
          onChange={chooseFile}
          disabled={loading}
        />
        <span className="mx-auto mb-3 flex h-11 w-11 items-center justify-center rounded-xl bg-blue-100 text-xl text-blue-700">
          PDF
        </span>
        <span className="block text-sm font-medium text-slate-800">
          {file ? file.name : "Click to choose a PDF"}
        </span>
        <span className="mt-1 block text-xs text-slate-500">
          {file ? `${(file.size / 1024 / 1024).toFixed(2)} MB` : "PDF files only"}
        </span>
      </label>

      <button
        type="button"
        onClick={handleUpload}
        disabled={!file || loading}
        className="mt-4 w-full rounded-xl bg-blue-700 px-4 py-3 text-sm font-semibold text-white transition hover:bg-blue-800 disabled:cursor-not-allowed disabled:bg-slate-300"
      >
        {loading ? "Uploading and processing..." : "Upload document"}
      </button>

      {error && (
        <p className="mt-4 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">
          {error}
        </p>
      )}

      {result && (
        <div className="mt-4 rounded-xl border border-emerald-200 bg-emerald-50 p-4">
          <p className="font-medium text-emerald-800">{result.message}</p>
          <p className="mt-1 text-sm text-emerald-700">
            {result.file_name} · {result.page_count} pages · {result.stored_chunk_count} chunks stored
          </p>
        </div>
      )}
    </section>
  );
}

export default PdfUpload;
