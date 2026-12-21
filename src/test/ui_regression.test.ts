/**
 * UI 层回归用例。
 *
 * vite.config.ts 的测试环境是 node（无 jsdom 依赖），这里用轻量 DOM/浏览器 API
 * mock 动态加载 app.ts 并取出 __app 实例，直接验证交互行为。
 */
import { describe, expect, it, vi } from 'vitest';
import pageHtml from '../../index.html?raw';
import { formatDistance } from '../core/calibration';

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
  tagName: string;
  children: MockEl[];
  replaceChildren(...kids: MockEl[]): void;
};

/** 从真实 index.html 读取 result-panel 的 class，避免 mock 预设状态掩盖页面改动 */
function realResultPanelClasses(): string[] {
  const tag = pageHtml.match(/<section[^>]*id="result-panel"[^>]*>/);
  if (!tag) throw new Error('index.html 中找不到 result-panel');
  const cls = tag[0].match(/class="([^"]*)"/);
  return cls ? cls[1].split(/\s+/).filter(Boolean) : [];
}

function installDom(): { els: Record<string, MockEl>; raf: ReturnType<typeof vi.fn> } {
  const els: Record<string, MockEl> = {};
  const ctx2d: Record<string, unknown> = {};
  for (const name of [
    'clearRect', 'drawImage', 'beginPath', 'arc', 'stroke', 'fill', 'fillText',
    'moveTo', 'lineTo', 'closePath', 'save', 'restore', 'setTransform',
  ]) ctx2d[name] = () => {};

  const make = (id: string): MockEl => {
    if (els[id]) return els[id];
    // 结果面板的初始类来自真实页面标记，而不是测试里写死的预设值
    const classes = new Set<string>(id === 'result-panel' ? realResultPanelClasses() : []);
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
      tagName: 'DIV',
      children: [],
      replaceChildren(...kids: MockEl[]) { this.children = kids; },
    };
    els[id] = el;
    return el;
  };

  let created = 0;
  const raf = vi.fn(() => 1);
  const setGlobal = (name: string, value: unknown) =>
    Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });

  setGlobal('document', {
    getElementById: make,
    createElement: (tag: string) => {
      const el = make(`__created_${tag}_${++created}`);
      el.tagName = tag.toUpperCase();
      return el;
    },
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
      intrinsics: { focalLength: 1000, principalX: 960, principalY: 540 },
      pose: null, cameraHeightMeters: null,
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

// ---------------------------------------------------------------- AI 评审意见回归

const CALIB = {
  H_imgToGround: [0.01, 0, 0, 0, 0.01, 0, 0, 0, 1],
  H_groundToImg: [100, 0, 0, 0, 100, 0, 0, 0, 1],
  intrinsics: { focalLength: 1000, principalX: 960, principalY: 540 },
  pose: null, cameraHeightMeters: null,
  reference: { name: 'x', widthMeters: 0.1, heightMeters: 0.1 },
  reprojectionError: 0,
};

describe('AI 评审意见回归', () => {
  it('结果面板初始类来自真实 index.html（而非 mock 预设）', async () => {
    const { els } = await boot();
    expect(realResultPanelClasses()).toContain('hidden');
    expect(els['result-panel'].classes).toEqual(new Set(realResultPanelClasses()));
    expect(els['result-panel'].classList.contains('hidden')).toBe(true);
  });

  it('下拉框用 DOM API 构造 option，设备名不被当作 HTML 解析', async () => {
    const { app, els } = await boot();
    const a = app as unknown as Record<string, unknown>;
    const label = '<img src=x onerror=alert(1)>';
    a['devices'] = [{
      deviceId: 'id" onfocus="alert(2)', label, groupId: 'g', facing: 'back', virtual: false,
    }];
    (a['renderDeviceList'] as () => void)();
    expect(els['device-select'].innerHTML).toBe('');
    expect(els['device-select'].children).toHaveLength(1);
    const option = els['device-select'].children[0];
    expect(option.tagName).toBe('OPTION');
    expect(option.value).toBe('id" onfocus="alert(2)');
    expect(option.textContent).toContain(label);
    // 参考物下拉同样不再用 innerHTML 拼接
    expect(els['reference-select'].innerHTML).toBe('');
    expect(els['reference-select'].children.length).toBeGreaterThan(0);
  });

  it('「开始移动测量」重启时清空旧终点与结果', async () => {
    const { app } = await boot();
    const a = app as unknown as Record<string, unknown>;
    a['calibration'] = CALIB;
    a['startPixel'] = { x: 100, y: 100 };
    a['endPixel'] = { x: 900, y: 500 };
    a['result'] = { straightDistanceMeters: 1 };
    a['mode'] = 'finished';
    (a['startMeasuring'] as () => void)();
    expect(a['mode']).toBe('measuring');
    expect(a['endPixel']).toBeNull();
    expect(a['result']).toBeNull();
  });

  it('无内参标定时跳过跟踪循环并明确提示曲线里程禁用', async () => {
    const { app, els } = await boot();
    const a = app as unknown as Record<string, unknown>;
    a['calibration'] = { ...CALIB, intrinsics: null };
    a['startPixel'] = { x: 100, y: 100 };
    (a['startMeasuring'] as () => void)();
    expect(a['trackingTimer']).toBe(0);
    expect(els['status'].textContent).toContain('曲线里程已禁用');
    expect(els['hint'].innerHTML).toContain('曲线里程不可用');
  });

  it('结果计算失败时终点可重新点选，不被 fallback 卡住', async () => {
    const { app, els } = await boot();
    const a = app as unknown as Record<string, unknown>;
    a['calibration'] = { ...CALIB, H_imgToGround: [0, 0, 0, 0, 0, 0, 0, 0, 0] };
    a['startPixel'] = { x: 100, y: 100 };
    a['mode'] = 'measuring';
    a['canvas'] = { width: 1920, height: 1080 };
    a['track'] = [];
    els['end-btn'].fire('click');
    expect(a['result']).toBeNull();
    expect(a['endPixel']).toBeNull();
    expect(a['mode']).toBe('measuring');
    expect(els['status'].textContent).toContain('重新点选终点');
  });

  it('按钮终点用当前帧的 ground→image 变换反投影，而非标定时的单应', async () => {
    const { app, els } = await boot();
    const a = app as unknown as Record<string, unknown>;
    a['calibration'] = CALIB;
    a['startPixel'] = { x: 100, y: 100 };
    a['mode'] = 'measuring';
    a['canvas'] = { width: 1920, height: 1080 };
    a['track'] = [];
    // 当前帧相对标定帧平移 (500, 200) 像素：视野中心对应的地面点已改变
    a['prevGroundToImage'] = [100, 0, 500, 0, 100, 200, 0, 0, 1];
    els['end-btn'].fire('click');
    const endpoint = a['endPixel'] as { x: number; y: number };
    expect(endpoint.x).toBeCloseTo(460, 6);
    expect(endpoint.y).toBeCloseTo(340, 6);
    const result = a['result'] as { endGround: { x: number; y: number } };
    expect(result.endGround.x).toBeCloseTo(4.6, 6);
    expect(result.endGround.y).toBeCloseTo(3.4, 6);
  });

  it('跟踪点不足时帧参考不推进，prevGroundToImage 保持同步', async () => {
    const { app } = await boot();
    const a = app as unknown as Record<string, unknown>;
    const old = { data: new Uint8ClampedArray(64 * 64).fill(120), width: 64, height: 64 };
    const fresh = { data: new Uint8ClampedArray(64 * 64).fill(130), width: 64, height: 64 };
    const pose = [2, 0, 0, 0, 2, 0, 0, 0, 1];
    a['calibration'] = CALIB;
    a['prevGray'] = old;
    a['trackedPoints'] = [];
    a['prevGroundToImage'] = pose;
    a['captureGrayFrame'] = () => fresh;
    (a['processTrackingFrame'] as () => void)();
    expect(a['prevGray']).toBe(old);
    expect(a['prevGroundToImage']).toEqual(pose);
  });

  it('单应估计失败时帧参考与姿态均不推进', async () => {
    const { app } = await boot();
    const a = app as unknown as Record<string, unknown>;
    const old = { data: new Uint8ClampedArray(64 * 64).fill(120), width: 64, height: 64 };
    const fresh = { data: new Uint8ClampedArray(64 * 64).fill(130), width: 64, height: 64 };
    const pose = [2, 0, 0, 0, 2, 0, 0, 0, 1];
    a['calibration'] = { ...CALIB, intrinsics: null };
    a['prevGray'] = old;
    a['trackedPoints'] = [{ x: 5, y: 5 }, { x: 10, y: 10 }, { x: 20, y: 20 }, { x: 30, y: 30 }];
    a['prevGroundToImage'] = pose;
    a['captureGrayFrame'] = () => fresh;
    (a['processTrackingFrame'] as () => void)();
    expect(a['prevGray']).toBe(old);
    expect(a['prevGroundToImage']).toEqual(pose);
  });

  it('相对倍率以已探测的主摄等效焦距为基准', async () => {
    const { app, els } = await boot();
    const a = app as unknown as Record<string, unknown>;
    a['primaryFocalMM'] = 52;
    (a['renderDeviceInfo'] as (d: unknown, f: number | null, z: number | null) => void)(
      { deviceId: 'cam', label: 'camera 2', groupId: 'g', facing: 'back', virtual: false },
      78, null,
    );
    expect(els['device-info'].innerHTML).toContain('1.50×');
  });

  it('实时距起点距离按当前帧单应反投影，随镜头移动变化', async () => {
    const { app, els } = await boot();
    const a = app as unknown as Record<string, unknown>;
    a['calibration'] = CALIB;
    a['startPixel'] = { x: 0, y: 0 };
    a['canvas'] = { width: 1920, height: 1080 };
    a['odometry'] = { positions: [], curveDistance: 0, trackedPoints: 42 };
    a['prevGroundToImage'] = null;

    (a['updateLiveReadout'] as () => void)();
    const baseline = els['live-distance'].textContent;
    expect(baseline).toBe(formatDistance(Math.hypot(9.6, 5.4)));

    // 当前帧相对标定帧的投影平移了 200 像素，画面中心对应的地面点应随之变化
    a['prevGroundToImage'] = [100, 0, 200, 0, 100, 0, 0, 0, 1];
    (a['updateLiveReadout'] as () => void)();
    expect(els['live-distance'].textContent).toBe(formatDistance(Math.hypot(7.6, 5.4)));
    expect(els['live-distance'].textContent).not.toBe(baseline);
  });
});
