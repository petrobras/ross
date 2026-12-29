// 2D or 3D: which figure the rotor panel shows, and what it asks the server for.
//
// WHY THIS BATTERY EXISTS. The 3D view saves the server its slowest step --
// ROSS's 2D figure, about a second on a large rotor -- by not asking for it.
// That makes the 2D figure able to fall behind the project, and the one thing
// that must never happen is the panel showing a 2D rotor that is not the one in
// the lists. So the claims are about the requests: 3D asks for no figure,
// coming back to 2D after an edit asks for one there and then, and the choice
// survives a reload.
//
// Node has no WebGL and no three.js, which is itself a case worth pinning: the
// 3D view has to say so on screen instead of throwing.
import fs from 'node:fs';
import { clearDom, disk, node, registerSelector, useFakeTimers } from './fake_dom.js';

const clock = useFakeTimers();

// The 3D view logs why it could not draw; kept here to check it did.
const logged = [];
console.error = (...args) => logged.push(args.join(' '));

let bodies = [];
let answer = () => ({ status: 'success', mass: 1, ip: 1, scene: { kind: 'rotor', nodes: [], shafts: [] } });
// A build that takes its time, as ROSS solving a tilting pad does: held until
// `release()`, and cancelled, as a real fetch is, when its signal aborts.
let holding = false;
let releases = [];
const release = () => { releases.forEach(go => go()); releases = []; };
globalThis.fetch = async (path, options = {}) => {
    const body = options.body ? JSON.parse(options.body) : null;
    if (String(path).includes('/build_rotor')) bodies.push(body);
    if (holding && String(path).includes('/build_rotor')) {
        await new Promise((go, stop) => {
            releases.push(go);
            if (options.signal) {
                options.signal.addEventListener('abort', () => {
                    const error = new Error('aborted');
                    error.name = 'AbortError';
                    stop(error);
                });
            }
        });
    }
    const reply = answer(body);
    if (body && body.figure && reply.status === 'success') reply.plot_json = JSON.stringify({ data: [], layout: {} });
    return { ok: true, status: 200, json: async () => reply };
};

const { state } = await import('../../frontend/core/state.js');
const { t } = await import('../../frontend/core/i18n.js');
const { buildRotorLive, setRotorView, startRotorViewToggle } = await import('../../frontend/features/modeling.js');

let ok = 0, failed = 0;
function check(description, condition) {
    if (condition) { ok++; console.log('  ok      ' + description); }
    else { failed++; console.log('  FAILED  ' + description); }
}
const settle = ms => clock.advance(ms);

function prepare() {
    clearDom();
    const buttons = ['2d', '3d'].map(view => {
        const button = node('button-' + view);
        button.dataset.view = view;
        return button;
    });
    registerSelector('[data-action="set-rotor-view"]', buttons);
    state.projectData = {
        materials: [], shafts: [{ n: '0', L: '500', odl: '50' }], disks: [], gears: [],
        couplings: [], seals: [], bearings: [], pointmasses: [],
    };
    bodies = [];
    return buttons;
}
const pressed = buttons => buttons.map(b => b.getAttribute('aria-pressed')).join(',');

// --- the default is ROSS's figure ------------------------------------------------
console.log('\nThe 2D figure, as before');

disk.content = {};
let buttons = prepare();
startRotorViewToggle();
check('with nothing remembered the panel opens on the 2D figure',
    node('plot-rotor').hidden === false && node('rotor-3d').hidden === true && pressed(buttons) === 'true,false');
buildRotorLive();
await settle(700);
check('and a build asks for the figure', bodies.length === 1 && bodies[0].figure === true);

// --- 3D ------------------------------------------------------------------------------
console.log('\nThe 3D view');

setRotorView('3d');
await settle(50);
check('the 3D view takes the panel, and the vertical scale goes with the 2D figure',
    node('plot-rotor').hidden === true && node('rotor-3d').hidden === false && node('rotor-scale').hidden === true);
check('the buttons say which one is on', pressed(buttons) === 'false,true');
check('the choice is remembered', disk.content['ross-rotor-view'] === '3d');
check('without WebGL or three.js the panel says so instead of throwing',
    node('rotor-3d-message').hidden === false && node('rotor-3d-message').textContent === t('rotor3dUnavailable'));
check('and the reason goes to the console for whoever looks', logged.some(line => line.startsWith('3D view:')));

bodies = [];
buildRotorLive();
await settle(700);
check('an edit with the 3D view up asks for the scene and not the figure',
    bodies.length === 1 && bodies[0].figure === false);

// --- back to 2D --------------------------------------------------------------------
console.log('\nBack to the 2D figure');

bodies = [];
setRotorView('2d');
await settle(50);
check('the figure built while in 3D is asked for at once, not left behind the project',
    bodies.length === 1 && bodies[0].figure === true);
bodies = [];
setRotorView('2d');
await settle(50);
check('and not again when it is already current', bodies.length === 0);

// --- remembered across a reload ----------------------------------------------------------
console.log('\nA reload');

disk.content['ross-rotor-view'] = '3d';
buttons = prepare();
startRotorViewToggle();
check('opens on the view the person left', node('rotor-3d').hidden === false && pressed(buttons) === 'false,true');
disk.content['ross-rotor-view'] = 'sideways';
buttons = prepare();
startRotorViewToggle();
check('and on 2D when what is stored is not a view', node('plot-rotor').hidden === false);

// --- a build that takes its time ------------------------------------------------------
console.log('\nA long build');

// What the person sees of a build: dimmed and closed to the pointer, and the
// card that says it is computing.
const closed = id => node(id).style.opacity === '0.4' && node(id).style.pointerEvents === 'none';
const open = id => node(id).style.opacity === '1' && node(id).style.pointerEvents === 'auto';

disk.content['ross-rotor-view'] = '3d';
buttons = prepare();
startRotorViewToggle();
holding = true;
buildRotorLive();
await settle(650);
check('the 3D view is closed to the pointer while ROSS builds', node('rotor-3d').style.pointerEvents === 'none');
await settle(550);
check('and after half a second says it is computing, as the 2D figure does',
    node('rotor-3d-busy').hidden === false && node('rotor-3d-busy').innerHTML.includes(t('computingElement')));
release();
await settle(50);
check('the answer takes the card down and opens the view again', node('rotor-3d-busy').hidden === true && open('rotor-3d'));

// A tilting pad: long enough to switch views in the middle. The build started
// in 3D is overtaken by the one the 2D figure asks for, and returns without a
// word -- it must not leave the 3D view closed for good.
buildRotorLive();
await settle(1200);
check('(a build under way in 3D)', closed('rotor-3d') || node('rotor-3d-busy').hidden === false);
setRotorView('2d');
await settle(50);
check('switching to 2D in the middle takes the 3D view\'s card down and opens it again',
    node('rotor-3d-busy').hidden === true && open('rotor-3d'));
check('while the 2D figure is the one waiting now', closed('plot-rotor'));
setRotorView('3d');
await settle(50);
check('and back in 3D, the view answers the pointer', open('rotor-3d') && node('rotor-3d-busy').hidden === true);
release();
await settle(50);
check('the 2D build answered, nothing is left closed', open('plot-rotor') && open('rotor-3d'));

// A rotor ROSS refuses after a long wait: the card goes with the message.
buildRotorLive();
await settle(1200);
answer = () => ({ status: 'error', message: 'no film' });
release();
await settle(50);
check('a refusal takes the card down too', node('rotor-3d-busy').hidden === true && open('rotor-3d'));
holding = false;
answer = () => ({ status: 'success', mass: 1, ip: 1, scene: { kind: 'rotor', nodes: [], shafts: [] } });

// --- what the 3D view says when there is nothing to draw ---------------------------------
console.log('\nNothing to draw');

disk.content['ross-rotor-view'] = '3d';
buttons = prepare();
startRotorViewToggle();
answer = () => ({ status: 'error', message: 'Add at least one Shaft!' });
buildRotorLive();
await settle(700);
check('a rotor ROSS refuses is said in the 3D view too',
    node('rotor-3d-message').hidden === false && node('rotor-3d-message').textContent.includes('Add at least one Shaft!'));
state.projectData.shafts = [];
buildRotorLive();
await settle(700);
check('and so is a project with no shaft yet', node('rotor-3d-message').textContent === t('addOneShaft'));

// The 2D figure's place, empty: the line, and the button that opens the
// shaft form (features/modeling.js, `addFirstShaft`).
disk.content['ross-rotor-view'] = '2d';
buttons = prepare();
startRotorViewToggle();
state.projectData.shafts = [];
buildRotorLive();
await settle(700);
const emptyFigure = node('plot-rotor').innerHTML;
check('an empty project\'s 2D place says so, with the button that adds the first shaft',
    emptyFigure.includes(t('addOneShaft')) && emptyFigure.includes('data-action="add-first-shaft"')
    && emptyFigure.includes(t('addFirstShaft')));

// The bar over the figure: its 2D/3D buttons stay on screen with no shaft --
// they are still the way between the two views -- and only what it reads of a
// rotor waits for one (style.css, `.rotor-info:not(.has-readings)`).
function classesOf(element) {
    const names = new Set();
    element.classList = {
        add: name => names.add(name),
        remove: name => names.delete(name),
        contains: name => names.has(name),
        toggle: (name, on) => ((on === undefined ? !names.has(name) : on) ? names.add(name) : names.delete(name)),
    };
    return names;
}
const bar = classesOf(node('rotor-info'));
node('rotor-info').style.opacity = '';
buildRotorLive();
await settle(700);
check('with no shaft, the bar reads nothing, and is not hidden whole',
    !bar.has('has-readings') && node('rotor-info').style.opacity !== '0');
state.projectData.shafts = [{ n: '0', L: '500', odl: '50' }];
answer = () => ({ status: 'success', mass: 1, ip: 1, scene: { kind: 'rotor', nodes: [], shafts: [] } });
buildRotorLive();
await settle(700);
check('a rotor built, it reads its mass and inertia', bar.has('has-readings'));
answer = () => ({ status: 'error', message: 'no film' });
buildRotorLive();
await settle(700);
check('a rotor ROSS refuses, it reads nothing again', !bar.has('has-readings'));
const css = fs.readFileSync(new URL('../../frontend/style.css', import.meta.url), 'utf8');
check('and its 2D/3D buttons are kept out of what is hidden',
    /\.rotor-info:not\(\.has-readings\) > :not\(\.rotor-view\)/.test(css)
    && !/\n\.rotor-info \{[^}]*opacity\s*:\s*0/.test(css));

// A sketch left open in the 3D view (features/sketch3d.js) holds the view as a
// tool. It keeps the 3D view's own message and button out of its way, and
// nothing else: the 2D figure, seen after switching views, still has to follow
// the project -- not show the rotor that was there before, with its mass.
console.log('\nA sketch left open in 3D');

const { useTool } = await import('../../frontend/features/rotor3d.js');
disk.content['ross-rotor-view'] = '2d';
buttons = prepare();
startRotorViewToggle();
const readings = classesOf(node('rotor-info'));
answer = () => ({ status: 'success', mass: 1, ip: 1, scene: { kind: 'rotor', nodes: [], shafts: [] } });
buildRotorLive();
await settle(700);
check('a rotor built in 2D, with its readings', readings.has('has-readings') && !node('plot-rotor').innerHTML.includes(t('addOneShaft')));
node('rotor-3d-first-shaft').hidden = true;
node('rotor-3d-message').textContent = 'the sketch';
useTool({ onRotor() {} });
state.projectData.shafts = [];
buildRotorLive();
await settle(700);
check('its shafts deleted under an open sketch, the 2D figure says the project is empty',
    node('plot-rotor').innerHTML.includes('data-action="add-first-shaft"'));
check('and reads no mass or inertia', !readings.has('has-readings'));
check('while the 3D view, the sketch\'s, keeps its button and message out of the way',
    node('rotor-3d-first-shaft').hidden === true && node('rotor-3d-message').textContent === 'the sketch');
useTool(null);

console.log('\n' + ok + ' checks ok, ' + failed + ' failed');
process.exit(failed ? 1 : 0);
