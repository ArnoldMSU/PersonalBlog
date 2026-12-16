export interface GLState {
  gl: WebGLRenderingContext; p: WebGLProgram; W: number; H: number; dpr: number;
  u: (n: string) => WebGLUniformLocation | null;
}

/** Creates a WebGL program on a canvas that keeps its backing store in sync with its CSS size. */
export function glProgram(cv: HTMLCanvasElement, fs: string, vs: string, opts?: WebGLContextAttributes): GLState | null {
  const gl = cv.getContext('webgl', Object.assign({ antialias: true, preserveDrawingBuffer: true }, opts || {}));
  if (!gl) return null;
  const sh = (t: number, s: string) => {
    const o = gl.createShader(t)!; gl.shaderSource(o, s); gl.compileShader(o);
    if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(o));
    return o;
  };
  const p = gl.createProgram()!;
  gl.attachShader(p, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p); gl.useProgram(p);
  const st: GLState = { gl, p, W: 0, H: 0, dpr: 1, u: (n) => gl.getUniformLocation(p, n) };
  const rs = () => {
    st.dpr = Math.min(2, window.devicePixelRatio || 1); st.W = cv.clientWidth; st.H = cv.clientHeight;
    cv.width = Math.max(1, Math.round(st.W * st.dpr)); cv.height = Math.max(1, Math.round(st.H * st.dpr));
    gl.viewport(0, 0, cv.width, cv.height);
  };
  rs(); new ResizeObserver(rs).observe(cv);
  return st;
}
