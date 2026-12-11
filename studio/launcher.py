import socket
from threading import Thread
from time import monotonic, sleep

import uvicorn

from .server import DIST, create_app


def require_build():
    if not (DIST/"index.html").is_file():
        raise RuntimeError("Build the Studio frontend with npm ci and npm run build in studio_app")


def launch(path, *, verify=False):
    import webview

    app=create_app(path)
    if not app.state.hardware_error:
        require_build()
    elif verify:
        raise RuntimeError(app.state.hardware_error)
    listener=socket.socket()
    listener.bind(("127.0.0.1",0))
    listener.listen()
    port=listener.getsockname()[1]
    server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=port,
                                         log_level="info" if verify else "warning"))
    worker=Thread(target=server.run,kwargs={"sockets":[listener]},daemon=True)
    worker.start()
    result=[]
    try:
        deadline=monotonic()+15
        while not server.started:
            if monotonic()>deadline or not worker.is_alive():
                raise RuntimeError("Studio server could not start")
            sleep(.05)
        window=webview.create_window("Reframer Apex Cinema Studio",f"http://127.0.0.1:{port}/",
            width=1440,height=900,
            maximized=not verify,background_color="#0B0D12")
        def check():
            deadline=monotonic()+25
            try:
                if callable(verify):
                    verify(window)
                    result[:] = [True]
                    return
                while monotonic()<deadline:
                    try:
                        if window.evaluate_js("""(() => {
                            const v = document.querySelector('video');
                            const canvas = document.querySelector('[aria-label="Vertical program preview"]');
                            if (!document.querySelector('[data-studio-ready]') || !v ||
                                !canvas || canvas.width <= 1 || v.readyState < 2) return false;
                            if (window.studioSeekCheck === undefined) {
                                window.studioSeekCheck = Math.max(0, Math.min(v.duration - .2, v.currentTime + 1));
                                v.currentTime = window.studioSeekCheck;
                                return false;
                            }
                            if (window.studioPlaybackCheck === undefined) {
                                if (v.seeking || Math.abs(v.currentTime - window.studioSeekCheck) >= .05)
                                    return false;
                                window.studioPlaybackCheck = v.currentTime;
                                v.muted = true;
                                v.play().catch(e => { window.studioPlaybackError = String(e); });
                                return false;
                            }
                            if (v.currentTime - window.studioPlaybackCheck < .18) return false;
                            v.pause();
                            return true;
                        })()"""):
                            result[:]=[True]
                            break
                    except Exception as exc:
                        result[:] = [str(exc)]
                    sleep(.3)
                if not result or result[0] is not True:
                    result[:] = [window.evaluate_js("""(() => {
                        const v = document.querySelector('video');
                        return { title:document.title, address:location.href,
                                 ready:!!document.querySelector('[data-studio-ready]'),
                                 state:v?.readyState, videoError:v?.error?.message,
                                 time:v?.currentTime, target:window.studioSeekCheck, error:window.studioPlaybackError,
                                 body:document.body.innerText.slice(0,400) };
                    })()""")]
            finally:
                window.destroy()
        profile=path.parent/"webview2"
        profile.mkdir(exist_ok=True)
        webview.start(check if verify else None,gui="edgechromium",private_mode=False,
                      storage_path=str(profile.resolve()))
        if verify and (not result or result[0] is not True):
            raise RuntimeError(f"WebView2 verification did not finish: {result}")
    finally:
        server.should_exit=True
        worker.join(timeout=12)
        listener.close()
