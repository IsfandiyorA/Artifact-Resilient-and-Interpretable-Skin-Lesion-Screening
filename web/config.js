// Connected to Hugging Face Spaces Docker backend (IsfandiyorA/skinlesionai).
// When running locally on 127.0.0.1 / localhost, uses same-origin API automatically.
const isLocalhost =
  window.location.hostname === "127.0.0.1" ||
  window.location.hostname === "localhost" ||
  window.location.hostname.endsWith(".hf.space");

window.SKINLESIONAI_API_URL =
  window.SKINLESIONAI_API_URL ||
  (isLocalhost ? "" : "https://isfandiyora-skinlesionai.hf.space");
