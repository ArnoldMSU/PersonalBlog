/**
 * Hero portrait: the photo as a 4-level dot matrix ("INT2"); a round lens follows the pointer
 * and shows the real photo ("FP16"). Without a pointer it drifts by itself.
 */
import { glProgram } from './gl';
import { ptr } from './pointer';
import { animate, isMobile } from './loop';

const FS = `precision highp float;
uniform sampler2D TX; uniform vec2 R,M; uniform float L,IN,DPR;
vec2 uvOf(vec2 f){vec2 uv=f/R;uv.y=1.-uv.y;float ca=R.x/R.y;if(ca<1.)uv.x=(uv.x-.5)*ca+.5;else uv.y=(uv.y-.5)/ca+.44;return uv;}
float lum(vec3 c){return dot(c,vec3(.299,.587,.114));}
void main(){
  vec2 fc=gl_FragCoord.xy; vec3 ph=texture2D(TX,uvOf(fc)).rgb;
  float cs=9.*DPR; vec2 cell=floor(fc/cs); vec2 cc=(cell+.5)*cs;
  float l=lum(texture2D(TX,uvOf(cc)).rgb); float q=clamp(floor(pow(l,.8)*4.)/3.,0.,1.);
  float h=fract(sin(dot(cell,vec2(12.9898,78.233)))*43758.5453); float on=smoothstep(h*.75,h*.75+.25,IN);
  float r=length(fc-cc)/cs; float rad=mix(.07,.47,q)*on; float dm=smoothstep(rad+.06,rad-.06,r);
  vec3 col=mix(vec3(.075,.078,.088),vec3(.95,.955,.965),dm*(.3+.7*q));
  float d=length(fc-M); float inl=smoothstep(L,L-2.*DPR,d); col=mix(col,ph,inl*smoothstep(.2,.6,IN));
  float ring=smoothstep(1.2*DPR,0.,abs(d-L))*step(1.,L); col=mix(col,vec3(1.),ring*.85*smoothstep(.4,.9,IN));
  gl_FragColor=vec4(col,1.);
}`;

export function mountPortrait(cv: HTMLCanvasElement, lab: HTMLElement | null) {
  const s = glProgram(cv, FS, 'attribute vec2 a;void main(){gl_Position=vec4(a,0.,1.);}');
  if (!s) return;
  const gl = s.gl;
  const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const al = gl.getAttribLocation(s.p, 'a'); gl.enableVertexAttribArray(al); gl.vertexAttribPointer(al, 2, gl.FLOAT, false, 0, 0);
  const U: Record<string, WebGLUniformLocation | null> = {};
  ['TX', 'R', 'M', 'L', 'IN', 'DPR'].forEach((k) => { U[k] = s.u(k); });

  const img = new Image(); img.crossOrigin = 'anonymous';
  img.onload = () => {
    const tx = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tx);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, img);
    [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER].forEach((k) => gl.texParameteri(gl.TEXTURE_2D, k, gl.LINEAR));
    [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T].forEach((k) => gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE));
    cv.style.opacity = '1';
    const m = ptr(cv);
    const P = { t0: -1, lx: 0.5, ly: 0.4, lr: 0 };
    animate(cv, (t) => {
      if (P.t0 < 0) P.t0 = t;
      const intro = Math.min(1, (t - P.t0) / 2200);
      const ix = m.on ? m.x : 0.52 + 0.1 * Math.sin(t * 0.0004), iy = m.on ? m.y : 0.36 + 0.07 * Math.sin(t * 0.00063);
      P.lx += (ix - P.lx) * 0.12; P.ly += (iy - P.ly) * 0.12;
      const k = isMobile() ? (m.on ? 0.26 : 0.22) : (m.on ? 0.21 : 0.18);
      const tr = Math.min(s.W, s.H) * k; P.lr += (tr - P.lr) * 0.12;
      gl.uniform2f(U.R, cv.width, cv.height); gl.uniform2f(U.M, P.lx * cv.width, (1 - P.ly) * cv.height);
      gl.uniform1f(U.L, P.lr * s.dpr * intro); gl.uniform1f(U.IN, intro); gl.uniform1f(U.DPR, s.dpr);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (lab) {
        const x = P.lx * s.W + P.lr * 0.72, y = P.ly * s.H - P.lr * 0.72;
        lab.style.transform = `translate(${Math.min(s.W - lab.offsetWidth - 16, x).toFixed(1)}px,${Math.max(16, y - 32).toFixed(1)}px)`;
        lab.style.opacity = String(intro);
      }
    });
  };
  img.src = cv.dataset.src!;
}
