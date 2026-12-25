"""Bridge the unchanged localhost reward interface to a single worker on shared EFS."""
import json, uuid, os, time, sys, threading, traceback
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
root=Path(os.environ['WORK'])
queue=root/'queue'
run=Path(os.environ['RUN'])
os.umask(0o077)
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        if self.path!='/health':return self.send_error(404)
        self.send_response(200);self.end_headers();self.wfile.write(b'OK')
    def do_POST(self):
        if self.path!='/judge':return self.send_error(404)
        n=int(self.headers['Content-Length'])
        if not 0<n<4*2**20:return self.send_error(413)
        data=self.rfile.read(n)
        obj=json.loads(data)
        if (set(obj)!={'candidate','question','standard','model'} or obj['model']!='Qwen/Qwen3.5-4B'
             or not all(isinstance(x,str) for x in obj.values())):return self.send_error(400)
        key=f'{time.time_ns()}-{uuid.uuid4().hex}'
        tmp=queue/(key+'.writing')
        with tmp.open('xb') as f:f.write(data)
        tmp.rename(queue/(key+'.request'))
        reply=queue/(key+'.reply')
        start=time.monotonic()
        while time.monotonic()-start<270:
            try:
                content=reply.read_bytes()
                assert json.loads(content)['request']==key
                self.send_response(200)
                self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                with (run/'relay.jsonl').open('a') as f:
                    f.write(json.dumps(dict(key=key,time=time.time(),latency=time.monotonic()-start))+'\n')
                return
            except FileNotFoundError:
                time.sleep(.10)
        self.send_error(504)
class Server(ThreadingHTTPServer):
    request_queue_size=128
with Server(('127.0.0.1',int(sys.argv[1])),Handler) as httpd:
    print("RELAY ready",flush=True)
    (run/'relay.ready').write_text(str(os.getpid()))
    while not (run/'relay.finish').is_file():
        httpd.timeout=.8
        httpd.handle_request()
