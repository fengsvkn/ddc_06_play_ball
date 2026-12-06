"""Read-only RGB/YOLO dashboard. Proxies existing services; never opens CAN/camera."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse, json, urllib.request


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        try:
            if self.path.split('?')[0] == '/':
                content = (Path(__file__).parent/'vision_dashboard.html').read_bytes()
                kind = 'text/html; charset=utf-8'
                frame_id = None
            elif self.path.split('?')[0] in ('/rgb.jpg', '/detections.json'):
                source = ('http://127.0.0.1:8081/frame.jpg' if self.path.startswith('/rgb.jpg')
                          else 'http://127.0.0.1:8082/detections.json')
                with urllib.request.urlopen(source, timeout=.8) as response:
                    content = response.read()
                    kind = 'image/jpeg' if self.path.startswith('/rgb.jpg') else 'application/json'
                    frame_id = response.headers.get('X-Frame-Id')
            elif self.path == '/health':
                content = json.dumps({'read_only':True,'can_opened':False,'camera_opened':False}).encode()
                kind = 'application/json'
                frame_id = None
            elif self.path.split('?')[0] == '/inference.json':
                path=self.server.inference_dir/'latest.json'
                result=json.loads(path.read_text(encoding='utf-8'))
                import time
                result['preview_age_s']=time.monotonic()-result['control_time']
                result['preview_fresh']=0<=result['preview_age_s']<.5
                content=json.dumps(result).encode()
                kind='application/json'
                frame_id=None
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            if frame_id:
                self.send_header('X-Frame-Id', frame_id)
            self.end_headers()
            self.wfile.write(content)
        except (OSError, ValueError):
            self.send_error(503, 'Source not fresh or unavailable')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8083)
    parser.add_argument('--inference-dir',type=Path,default=Path(__file__).resolve().parents[2]/'evidence/visualization/live')
    args = parser.parse_args()
    server=ThreadingHTTPServer(('0.0.0.0', args.port), Handler)
    server.inference_dir=args.inference_dir
    server.serve_forever()
