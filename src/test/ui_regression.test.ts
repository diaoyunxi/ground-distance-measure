/**
 * UI 层回归用例。
 *
 * vite.config.ts 的测试环境是 node（无 jsdom 依赖），这里用轻量 DOM/浏览器 API
 * mock 动态加载 app.ts 并取出 __app 实例，直接验证交互行为。
 */
import { describe, expect, it, vi } from 'vitest';

type MockEl = {
  id: string;
  textContent: string;
  innerHTML: string;
  value: string;
  max: string;
  disabled: boolean;
  width: number;
  height: number;
  style: Record<string, string>;
  classList: { add(c: string): void; remove(c: string): void; contains(c: string): boolean };
  classes: Set<string>;
  handlers: Record<string, ((e?: unknown) => void)[]>;
  addEventListener(type: string, fn: (e?: unknown) => void): void;
  fire(type: string, e?: unknown): void;
  getContext(): Record<string, unknown>;
  getBoundingClientRect(): { left: number; top: number; width: number; height: number };
  parentElement: { clientWidth: number; clientHeight: number; style: Record<string, string>; parentElement: unknown };
};

function installDom(): { els: Record<string, MockEl>; raf: ReturnType<typeof vi.fn> } {
  const els: Record<string, MockEl> = {};
  const ctx2d: Record<string, unknown> = {};
  for (const name of [
    'clearRect', 'drawImage', 'beginPath', 'arc', 'stroke', 'fill', 'fillText',
    'moveTo', 'lineTo', 'closePath', 'save', 'restore', 'setTransform',
  ]) ctx2d[name] = () => {};

  const make = (id: string): MockEl => {
    if (els[id]) return els[id];
    const classes = new Set<string>(id === 'result-panel' ? ['card', 'hidden'] : []);
    const el: MockEl = {
      id, textContent: '', innerHTML: '', value: '', max: '', disabled: false,
      width: 0, height: 0, style: {}, classes,
      classList: {
        add: (c) => classes.add(c),
        remove: (c) => classes.delete(c),
        contains: (c) => classes.has(c),
      },
      handlers: {},
      addEventListener(type, fn) { (this.handlers[type] ||= []).push(fn); },
      fire(type, e) { (this.handlers[type] || []).forEach((f) => f(e)); },
      getContext: () => ctx2d,
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1920, height: 1080 }),
      parentElement: {
        clientWidth: 1920, clientHeight: 1080, style: {},
        parentElement: { clientHeight: 900 },
      },
    };
    els[id] = el;
    return el;
  };

  const raf = vi.fn(() => 1);
  const setGlobal = (name: string, value: unknown) =>
    Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });

  setGlobal('document', {
    getElementById: make,
    createElement: () => make('__offscreen'),
    addEventListener: () => {},
  });
  setGlobal('window', {
    innerHeight: 900,
    addEventListener: () => {},
    removeEventListener: () => {},
    setInterval: () => 7,
    clearInterval: () => {},
  });
  setGlobal('navigator', {
    mediaDevices: {
      getUserMedia: async () => ({ getTracks: () => [] }),
      enumerateDevices: async () => [],
    },
    clipboard: { writeText: async () => {} },
  });
  setGlobal('requestAnimationFrame', raf);
  setGlobal('cancelAnimationFrame', () => {});
  return { els, raf };
}

async function boot(): Promise<{ app: Record<string, unknown>; els: Record<string, MockEl> }> {
  const { els } = installDom();
  vi.resetModules();
  await import('../ui/app');
  // app.ts 末尾把实例挂到 window.__app 作为调试入口
  const w = (globalThis as unknown as { window: { __app?: unknown } }).window;
  return { app: w.__app as Record<string, unknown>, els };
}

describe('UI 交互回归', () => {
  it('cacheElements 覆盖 updateLiveReadout 使用的 live-track 元素', async () => {
    const { app, els } = await boot();
    expect(app['els']).toBeDefined();
    expect((app['els'] as Record<string, unknown>)['live-track']).toBe(els['live-track']);

    // 造一份标定，让 updateLiveReadout 能跑到跟踪点数分支
    const calibration = {
      H_imgToGround: [1, 0, 0, 0, 1, 0, 0, 0, 1],
      H_groundToImg: [1, 0, 0, 0, 1, 0, 0, 0, 1],
      intrinsics: null, pose: null, cameraHeightMeters: null,
      reference: { name: 'x', widthMeters: 0.1, heightMeters: 0.1 },
      reprojectionError: 0,
    };
    (app as unknown as { calibration: unknown }).calibration = calibration;
    (app as unknown as { startPixel: unknown }).startPixel = { x: 10, y: 10 };
    (app as unknown as { canvas: { width: number; height: number } }).canvas.width = 1920;
    (app as unknown as { canvas: { width: number; height: number } }).canvas.height = 1080;
    (app as unknown as { odometry: unknown }).odometry = {
      positions: [], curveDistance: 0, trackedPoints: 42,
    };
    (app as unknown as { updateLiveReadout: () => void }).updateLiveReadout();
    expect(els['live-track'].textContent).toBe('42 个特征点');
  });

  it('结果面板初始隐藏，完成后显示', async () => {
    const { app, els } = await boot();
    expect(els['result-panel'].classList.contains('hidden')).toBe(true);
    (app as unknown as { showPanel: (id: string) => void }).showPanel('result-panel');
    expect(els['result-panel'].classList.contains('hidden')).toBe(false);
  });

  it('点选起点后自动启动跟踪循环', async () => {
    const { app } = await boot();
    const calibration = {
      H_imgToGround: [1, 0, 0, 0, 1, 0, 0, 0, 1],
      H_groundToImg: [1, 0, 0, 0, 1, 0, 0, 0, 1],
      intrinsics: null, pose: null, cameraHeightMeters: null,
      reference: { name: 'x', widthMeters: 0.1, heightMeters: 0.1 },
      reprojectionError: 0,
    };
    const a = app as unknown as Record<string, unknown>;
    a['calibration'] = calibration;
    a['mode'] = 'calibrated';
    a['canvas'] = { width: 1920, height: 1080 };
    (a['overlay'] as MockEl).fire('pointerdown', { clientX: 300, clientY: 200 });
    expect(a['mode']).toBe('measuring');
    expect(a['trackingTimer']).toBe(7); // window.setInterval 的 mock 值
  });

  it('「标记终点」按钮未点画面时以视野中心为终点并产出结果', async () => {
    const { app, els } = await boot();
    const calibration = {
      H_imgToGround: [0.01, 0, 0, 0, 0.01, 0, 0, 0, 1],
      H_groundToImg: [100, 0, 0, 0, 100, 0, 0, 0, 1],
      intrinsics: null, pose: null, cameraHeightMeters: null,
      reference: { name: 'x', widthMeters: 0.1, heightMeters: 0.1 },
      reprojectionError: 0,
    };
    const a = app as unknown as Record<string, unknown>;
    a['calibration'] = calibration;
    a['startPixel'] = { x: 100, y: 100 };
    a['mode'] = 'measuring';
    a['canvas'] = { width: 1920, height: 1080 };
    a['track'] = [];
    els['end-btn'].fire('click');
    expect(a['endPixel']).toEqual({ x: 960, y: 540 });
    expect(a['result']).not.toBeNull();
    expect(a['mode']).toBe('finished');
    expect(els['result-panel'].classList.contains('hidden')).toBe(false);
  });
});
