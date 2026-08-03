export const API_BASE_URL =
  import.meta.env.VITE_BACKEND_URL || "http://127.0.0.1:8000";

async function handleResponse(response) {
  const data = await response.json().catch(() => null);

  if (!response.ok) {
    const detail = data?.detail;
    const message =
      typeof detail === "string"
        ? detail
        : data?.message || "Something went wrong. Please try again.";

    throw new Error(message);
  }

  return data;
}

export async function uploadPdf(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE_URL}/documents/upload`, {
    method: "POST",
    body: formData,
  });

  return handleResponse(response);
}

export async function askQuestion(question, documentId, topK) {
  const requestBody = {
    document_id: documentId,
    question,
  };

  // Omitting top_k lets the backend's configured final limit be authoritative.
  if (topK !== undefined) requestBody.top_k = topK;

  const response = await fetch(`${API_BASE_URL}/chat/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(requestBody),
  });

  return handleResponse(response);
}

export async function getVectorDbStats() {
  const response = await fetch(`${API_BASE_URL}/documents/vector-db/stats`);
  return handleResponse(response);
}
