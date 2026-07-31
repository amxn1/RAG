"""
Modern ChatBot Frontend for RAG System
Serves a static HTML/CSS/JS frontend and provides API endpoints for chat.
"""

import json
import os
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from urllib.parse import urlparse, parse_qs, urlencode
import threading
from pathlib import Path

# Import our RAG components
from inference import InferenceEngine
from config import get_config

# Global engine instances (singleton per backend type)
_engines = {}
_engines_lock = threading.Lock()

def get_engine(backend_type: str = "local", **backend_kwargs):
    """Get or create an inference engine for the specified backend type."""
    global _engines
    key_parts = [backend_type]
    for k in sorted(backend_kwargs.keys()):
        key_parts.append(f"{k}={backend_kwargs[k]}")
    cache_key = ":".join(key_parts)

    with _engines_lock:
        engine = _engines.get(cache_key)
        if engine is None or (hasattr(engine, 'backend') and engine.backend is not None and hasattr(engine.backend, 'is_available') and not engine.backend.is_available()):
            config = get_config()
            engine = InferenceEngine(
                config=config,
                backend_type=backend_type,
                **backend_kwargs
            )
            _engines[cache_key] = engine
        return engine

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Handle requests in a separate thread."""
    daemon_threads = True
    allow_reuse_address = True

class RequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed_url = urlparse(self.path)
        path = parsed_url.path

        if path == '/api/source-image':
            self.serve_source_image(parsed_url)
        # Serve static files
        elif path == '/' or path == '/index.html':
            self.serve_static_file('index.html', 'text/html')
        elif path.endswith('.css'):
            self.serve_static_file(path[1:], 'text/css')
        elif path.endswith('.js'):
            self.serve_static_file(path[1:], 'application/javascript')
        elif path == '/favicon.ico':
            self.send_error(404, "Not Found")
        else:
            # Try to serve from frontend directory
            self.serve_static_file(path[1:], self.guess_type(path))

    def do_POST(self):
        parsed_url = urlparse(self.path)
        path = parsed_url.path
        print(f"DEBUG: Request path: '{path}'")

        if path == '/api/chat' or path == '/chat':
            self.handle_chat_post()
        else:
            self.send_error(404, "Not Found")

    def handle_chat_post(self):
        content_length = int(self.headers.get('Content-Length', 0))
        if content_length == 0:
            self.send_error_response(400, "Empty body")
            return

        body = self.rfile.read(content_length)
        try:
            data = json.loads(body.decode('utf-8'))
        except json.JSONDecodeError:
            self.send_error_response(400, "Invalid JSON")
            return

        message = data.get('message', '').strip()
        if not message:
            self.send_error_response(400, "Message is required")
            return

        # Optional parameters
        top_k = data.get('top_k', 5)
        temperature = data.get('temperature', 0.7)
        backend_type = data.get('backend', 'local')  # New: backend selection
        backend_kwargs = {}

        # Pass backend-specific parameters
        if backend_type == 'ollama':
            backend_kwargs = {
                'host': data.get('ollama_host', 'http://localhost:11434'),
                'model': data.get('ollama_model', 'llama2')
            }

        try:
            engine = get_engine(backend_type=backend_type, **backend_kwargs)
            result = engine.ask(
                question=message,
                top_k=top_k,
                temperature=temperature,
            )

            response_data = {
                'answer': result.get('answer', ''),
                'sources': self.add_source_image_urls(result.get('sources', [])),
                'citation_verified': result.get('citation_verified', False),
                'time_taken': result.get('time_taken', 0),
            }

            self.send_json_response(200, response_data)
        except Exception as e:
            print(f"Error processing chat: {e}")
            self.send_error_response(500, "Internal server error")

    def add_source_image_urls(self, sources):
        """Attach a same-origin page-image URL to page-aware retrieved sources."""
        enriched_sources = []
        for source in sources:
            enriched = dict(source)
            page_number = source.get('page_number')
            source_name = source.get('source')
            if source_name and page_number:
                params = {
                    'source': str(source_name),
                    'page': str(page_number),
                }
                if source.get('pdf_relative_path'):
                    params['path'] = str(source['pdf_relative_path'])
                enriched['image_url'] = f"/api/source-image?{urlencode(params)}"
            enriched_sources.append(enriched)
        return enriched_sources

    def serve_source_image(self, parsed_url):
        """Render a cited page from a PDF stored under data/raw_pdfs/."""
        params = parse_qs(parsed_url.query)
        source = params.get('source', [''])[0]
        relative_path = params.get('path', [''])[0]
        page_value = params.get('page', [''])[0]

        try:
            page_number = int(page_value)
            if page_number < 1:
                raise ValueError
        except (TypeError, ValueError):
            self.send_error_response(400, 'A valid page number is required')
            return

        if not source or Path(source).name != source:
            self.send_error_response(400, 'Invalid source document')
            return

        from config import RAW_PDFS_DIR
        raw_pdfs_dir = RAW_PDFS_DIR.resolve()
        pdf_path = None

        # Prefer the stored relative path; resolve it safely under raw_pdfs.
        if relative_path:
            candidate = (raw_pdfs_dir / relative_path).resolve()
            try:
                candidate.relative_to(raw_pdfs_dir)
            except ValueError:
                self.send_error_response(403, 'Invalid source path')
                return
            if candidate.is_file() and candidate.suffix.lower() == '.pdf' and candidate.name == source:
                pdf_path = candidate

        # Legacy indexes have only a filename, so support a safe filename lookup.
        if pdf_path is None:
            for candidate in raw_pdfs_dir.rglob('*.pdf'):
                if candidate.name.lower() == source.lower():
                    pdf_path = candidate
                    break

        if pdf_path is None:
            self.send_error_response(
                404,
                'Original PDF is unavailable. Reprocess the source PDFs and rebuild the index.',
            )
            return

        try:
            import fitz

            with fitz.open(pdf_path) as document:
                if page_number > len(document):
                    self.send_error_response(404, 'Page not found in the source PDF')
                    return
                page = document[page_number - 1]
                pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
                image_bytes = pixmap.tobytes('png')

            self.send_response(200)
            self.send_header('Content-Type', 'image/png')
            self.send_header('Content-Length', str(len(image_bytes)))
            self.send_header('Cache-Control', 'private, max-age=3600')
            self.end_headers()
            self.wfile.write(image_bytes)
        except Exception as e:
            print(f"Error rendering source image {pdf_path}: {e}")
            self.send_error_response(500, 'Unable to render the source page')

    def serve_static_file(self, rel_path, content_type=None):
        # Prevent directory traversal
        if '..' in rel_path or rel_path.startswith('/'):
            self.send_error(403, "Forbidden")
            return

        # Base directory is frontend/
        base_dir = Path(__file__).parent / 'frontend'
        file_path = (base_dir / rel_path).resolve()

        # Ensure the file is still inside base_dir
        try:
            file_path.relative_to(base_dir)
        except ValueError:
            self.send_error(403, "Forbidden")
            return

        if not file_path.is_file():
            self.send_error(404, "File Not Found")
            return

        try:
            with open(file_path, 'rb') as f:
                content = f.read()

            self.send_response(200)
            if content_type:
                self.send_header('Content-Type', content_type)
            else:
                self.send_header('Content-Type', self.guess_type(str(file_path)))
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            print(f"Error serving file {file_path}: {e}")
            self.send_error(500, "Internal Server Error")

    def guess_type(self, path):
        if path.endswith('.html'):
            return 'text/html'
        if path.endswith('.css'):
            return 'text/css'
        if path.endswith('.js'):
            return 'application/javascript'
        if path.endswith('.json'):
            return 'application/json'
        if path.endswith('.png'):
            return 'image/png'
        if path.endswith('.jpg') or path.endswith('.jpeg'):
            return 'image/jpeg'
        if path.endswith('.svg'):
            return 'image/svg+xml'
        return 'application/octet-stream'

    def send_json_response(self, status, data):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')  # For simplicity; adjust for production
        self.end_headers()
        self.wfile.write(json.dumps(data).encode('utf-8'))

    def send_error_response(self, status, message):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        response = {'error': message}
        self.wfile.write(json.dumps(response).encode('utf-8'))

    # Override to avoid logging every request
    def log_message(self, format, *args):
        # Uncomment to see logs
        # print("%s - - [%s] %s" % (self.address_string(), self.log_date_time_string(), format%args))
        pass

def run_server(port=7860, host=''):
    """Run the HTTP server."""
    server_address = (host, port)
    httpd = ThreadedHTTPServer(server_address, RequestHandler)
    host_display = host if host else 'localhost'

    # Pre-initialize local model engine in background thread so server starts immediately
    def _preload():
        print("[SERVER] Pre-loading local model & RAG pipeline in background...")
        try:
            get_engine("local")
            print("[SERVER] Local model & RAG pipeline pre-loaded and READY!")
        except Exception as e:
            print(f"[SERVER] Warning pre-loading local engine: {e}")

    threading.Thread(target=_preload, daemon=True).start()

    print(f"[SERVER] Serving on http://{host_display}:{port}")
    print("[SERVER] Press Ctrl+C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[SERVER] Shutting down...")
        httpd.server_close()

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run the RAG ChatBot server')
    parser.add_argument('--port', type=int, default=7860, help='Port to serve on')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind to')
    args = parser.parse_args()

    run_server(port=args.port, host=args.host)
