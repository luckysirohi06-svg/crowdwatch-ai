
const CACHE_NAME = "crowdwatch-ai-v1";

self.addEventListener("install", (event) => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    self.clients.claim()
  );
});

self.addEventListener("fetch", (event) => {
  // Let the browser handle network requests normally.
  // The Streamlit dashboard requires an internet connection.
});
