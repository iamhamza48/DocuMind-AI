import { useState } from "react";
import ChatBox from "./components/ChatBox";
import PdfUpload from "./components/PdfUpload";
import SourceList from "./components/SourceList";
import StatsBox from "./components/StatsBox";

function App() {
  const [sources, setSources] = useState([]);
  const [selectedDocument, setSelectedDocument] = useState(null);
  const [statsRefreshKey, setStatsRefreshKey] = useState(0);

  function handleUploadComplete(uploadResult) {
    setSelectedDocument(uploadResult);
    setSources([]);
    setStatsRefreshKey((currentKey) => currentKey + 1);
  }

  return (
    <div className="min-h-screen">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-5 sm:px-6 lg:px-8">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-700 font-bold text-white">
              D
            </div>
            <div>
              <h1 className="font-bold text-navy">DocuMind AI</h1>
              <p className="text-xs text-slate-500">Chat with your PDF documents</p>
            </div>
          </div>
          <span className="hidden rounded-full bg-blue-50 px-3 py-1.5 text-xs font-medium text-blue-700 sm:block">
            RAG-powered assistant
          </span>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-8 sm:px-6 lg:px-8">
        <div className="mb-8 max-w-2xl">
          <h2 className="text-3xl font-bold tracking-tight text-navy sm:text-4xl">
            Find answers inside your documents.
          </h2>
          <p className="mt-3 leading-7 text-slate-600">
            Upload a PDF, ask a question, and review the exact passages behind every answer.
          </p>
        </div>

        <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,1fr)_300px]">
          <div className="space-y-6">
            <PdfUpload onUploadComplete={handleUploadComplete} />
            <ChatBox
              onAnswer={setSources}
              selectedDocument={selectedDocument}
            />
            <SourceList sources={sources} />
          </div>
          <aside className="lg:sticky lg:top-6">
            <StatsBox refreshKey={statsRefreshKey} />
          </aside>
        </div>
      </main>

      <footer className="py-8 text-center text-xs text-slate-400">
        DocuMind AI · Answers grounded in your documents
      </footer>
    </div>
  );
}

export default App;
