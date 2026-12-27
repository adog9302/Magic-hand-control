import {
    HandLandmarker,
    FaceLandmarker,
    FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
import { BuddhaMode } from "./buddha-mode.js";
import { CosmosMode } from "./COSMOS/cosmos-mode.js";

const video = document.getElementById("camera");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const statusText = document.getElementById("status");
const handCount = document.getElementById("handCount");

let stream = null;
let detector = null;
let faceDetector = null;
let faceLandmarkerError = null;
let running = false;
let faceEyePositions = null;
let cameraStartAttempt = null;
let animationFrameId = null;
let lastVideoTime = -1;
let characterMode = "GOJO";

const powers = {
    ao: false,
    aka: false,
    murasaki: false
};
const fusionState = {
    phase: "idle",
    startedAt: 0,
    lockUntilRelease: false,
    poseFrames: 0,
    positions: null
};
let fusionContactDetected = false;

let purpleCharged = false;
let projectile = null;
let particles = [];
let murasakiChargeStartedAt = 0;
let murasakiAudioContext = null;
let murasakiAudioOutput = null;
let murasakiNoiseBuffer = null;
let murasakiChargeAudio = null;
const murasakiActiveSounds = new Set();
let murasakiAudioWarningShown = false;
let voiceMurasakiCharging = false;
let voiceMurasakiProjectile = false;
let voicePowerAnimationFrameId = null;
const voicePowerEffects = {
    aoUntil: 0,
    akaStartedAt: 0,
    akaUntil: 0
};
let waitingForPinchRelease = false;
let akaProjectile = null;
let akaParticles = [];
let akaWaitingForPinchRelease = false;
let visualFrameTime = 0;
const powerVisualPositions = {
    ao: null,
    aka: null,
    murasaki: null
};
const convergenceTrailStreams = {
    ao: { items: [], nextEmissionAt: 0 },
    aka: { items: [], nextEmissionAt: 0 },
    murasaki: { items: [], nextEmissionAt: 0 },
    akaProjectile: { items: [], nextEmissionAt: 0 },
    murasakiProjectile: { items: [], nextEmissionAt: 0 }
};
const CONVERGENCE_TRAIL_COLORS = {
    ao: ["#82e7ff", "#ffffff", "#42bfff"],
    aka: ["#ff4a3d", "#fff0e9", "#ff271c"],
    murasaki: ["#c96bff", "#ffffff", "#a638f5"]
};
let mana = 1000;
let lastManaUpdate = performance.now();
let manaWarningCost = 0;
let aoGestureActive = false;
let aoActive = false;
let akaGestureActive = false;
let akaActive = false;
let akaEffectStartedAt = 0;
let murasakiTouchActive = false;
let sixEyesAwakening = false;
let sixEyesUnlocked = false;
let sixEyesGestureLatched = false;
let clapArmed = true;
let previousPalmDistance = null;
let previousPalmSampleAt = 0;
let leftAwakeningMovement = null;
let rightAwakeningMovement = null;
let lastAwakeningMovementAt = 0;
let awakeningManaBoost = 0;
const handTracks = {
    left: { center: null, lastAt: 0, landmarks: null, rawLandmarks: null },
    right: { center: null, lastAt: 0, landmarks: null, rawLandmarks: null }
};
const leftPointingState = { active: false, candidate: null, frames: 0 };
const rightPointingState = { active: false, candidate: null, frames: 0 };
const rightPinchState = { active: false, pinchFrames: 0, releaseFrames: 0 };

const MAX_MANA = 1000;
const MANA_REGEN_PER_SECOND = 100;
const AO_MANA_COST = 100;
const AKA_MANA_COST = 100;
const AKA_PROJECTILE_MANA_COST = 300;
const MURASAKI_MANA_COST = 500;
const GESTURE_CONFIRMATION_FRAMES = 3;
const PINCH_STABILITY_FRAMES = 2;
const FUSION_CONVERGENCE_DURATION = 1100;
const FUSION_CHARGE_DURATION = 2400;

function activatePowerAudio() {
    const AudioContextConstructor =
        window.AudioContext || window.webkitAudioContext;

    if (!AudioContextConstructor) {
        if (!murasakiAudioWarningShown) {
            console.warn("Power audio is unavailable in this browser.");
            murasakiAudioWarningShown = true;
        }
        return;
    }

    if (!murasakiAudioContext) {
        try {
            murasakiAudioContext = new AudioContextConstructor();
            const compressor = murasakiAudioContext.createDynamicsCompressor();
            murasakiAudioOutput = murasakiAudioContext.createGain();
            compressor.threshold.value = -18;
            compressor.knee.value = 16;
            compressor.ratio.value = 8;
            compressor.attack.value = 0.003;
            compressor.release.value = 0.18;
            murasakiAudioOutput.gain.value = 0.55;
            murasakiAudioOutput.connect(compressor);
            compressor.connect(murasakiAudioContext.destination);
        } catch (error) {
            console.error("Could not initialize power audio.", error);
            murasakiAudioContext = null;
            murasakiAudioOutput = null;
            return;
        }
    }

    if (murasakiAudioContext.state === "suspended") {
        murasakiAudioContext.resume().catch(error => {
            console.error("Could not resume power audio.", error);
        });
    }
}

function getPowerNoiseBuffer() {
    if (murasakiNoiseBuffer) return murasakiNoiseBuffer;
    if (!murasakiAudioContext) return null;

    const sampleCount = murasakiAudioContext.sampleRate;
    murasakiNoiseBuffer = murasakiAudioContext.createBuffer(
        1,
        sampleCount,
        murasakiAudioContext.sampleRate
    );
    const samples = murasakiNoiseBuffer.getChannelData(0);
    for (let i = 0; i < sampleCount; i++) {
        samples[i] = Math.random() * 2 - 1;
    }
    return murasakiNoiseBuffer;
}

function trackPowerSound(source, nodes, powerName) {
    const sound = { source, nodes, powerName };
    murasakiActiveSounds.add(sound);
    source.onended = () => {
        murasakiActiveSounds.delete(sound);
        nodes.forEach(node => node.disconnect());
    };
    return sound;
}

function playPowerTone({
    type,
    frequency,
    endFrequency,
    filterType,
    filterFrequency,
    endFilterFrequency,
    gain,
    duration,
    delay = 0,
    attack = 0.015,
    powerName = "murasaki"
}) {
    if (!murasakiAudioContext || !murasakiAudioOutput) return;

    const context = murasakiAudioContext;
    const startAt = context.currentTime + delay;
    const endAt = startAt + duration;
    const oscillator = context.createOscillator();
    const filter = context.createBiquadFilter();
    const envelope = context.createGain();

    oscillator.type = type;
    oscillator.frequency.setValueAtTime(frequency, startAt);
    if (endFrequency) {
        oscillator.frequency.exponentialRampToValueAtTime(endFrequency, endAt);
    }
    filter.type = filterType;
    filter.frequency.setValueAtTime(filterFrequency, startAt);
    if (endFilterFrequency) {
        filter.frequency.exponentialRampToValueAtTime(
            endFilterFrequency,
            endAt
        );
    }
    envelope.gain.setValueAtTime(0.0001, startAt);
    envelope.gain.linearRampToValueAtTime(gain, startAt + attack);
    envelope.gain.exponentialRampToValueAtTime(0.0001, endAt);

    oscillator.connect(filter);
    filter.connect(envelope);
    envelope.connect(murasakiAudioOutput);
    trackPowerSound(oscillator, [oscillator, filter, envelope], powerName);
    oscillator.start(startAt);
    oscillator.stop(endAt + 0.01);
}

function playPowerNoise({
    filterType,
    filterFrequency,
    gain,
    duration,
    delay = 0,
    powerName = "murasaki"
}) {
    if (!murasakiAudioContext || !murasakiAudioOutput) return;
    const buffer = getPowerNoiseBuffer();
    if (!buffer) return;

    const context = murasakiAudioContext;
    const startAt = context.currentTime + delay;
    const source = context.createBufferSource();
    const filter = context.createBiquadFilter();
    const envelope = context.createGain();

    source.buffer = buffer;
    filter.type = filterType;
    filter.frequency.setValueAtTime(filterFrequency, startAt);
    envelope.gain.setValueAtTime(gain, startAt);
    envelope.gain.exponentialRampToValueAtTime(0.0001, startAt + duration);
    source.connect(filter);
    filter.connect(envelope);
    envelope.connect(murasakiAudioOutput);
    trackPowerSound(source, [source, filter, envelope], powerName);
    source.start(startAt);
    source.stop(startAt + duration);
}

function playAOSound() {
    playPowerTone({
        type: "sine",
        frequency: 190,
        endFrequency: 62,
        filterType: "lowpass",
        filterFrequency: 420,
        endFilterFrequency: 130,
        gain: 0.22,
        duration: 0.58,
        attack: 0.045,
        powerName: "ao"
    });
    playPowerTone({
        type: "triangle",
        frequency: 560,
        endFrequency: 1180,
        filterType: "bandpass",
        filterFrequency: 780,
        endFilterFrequency: 1450,
        gain: 0.095,
        duration: 0.38,
        attack: 0.025,
        powerName: "ao"
    });
    playPowerNoise({
        filterType: "bandpass",
        filterFrequency: 1150,
        gain: 0.065,
        duration: 0.24,
        powerName: "ao"
    });
}

function playAKASound() {
    playPowerTone({
        type: "sawtooth",
        frequency: 165,
        endFrequency: 48,
        filterType: "lowpass",
        filterFrequency: 430,
        endFilterFrequency: 125,
        gain: 0.24,
        duration: 0.56,
        attack: 0.012,
        powerName: "aka"
    });
    playPowerNoise({
        filterType: "lowpass",
        filterFrequency: 950,
        gain: 0.12,
        duration: 0.19,
        powerName: "aka"
    });
    playPowerTone({
        type: "triangle",
        frequency: 260,
        endFrequency: 105,
        filterType: "bandpass",
        filterFrequency: 380,
        endFilterFrequency: 210,
        gain: 0.09,
        duration: 0.42,
        attack: 0.01,
        powerName: "aka"
    });
}

function playAKAFireSound() {
    playPowerTone({
        type: "triangle",
        frequency: 118,
        endFrequency: 36,
        filterType: "lowpass",
        filterFrequency: 310,
        endFilterFrequency: 85,
        gain: 0.25,
        duration: 0.34,
        attack: 0.006,
        powerName: "aka"
    });
    playPowerNoise({
        filterType: "lowpass",
        filterFrequency: 820,
        gain: 0.13,
        duration: 0.18,
        powerName: "aka"
    });
    playPowerTone({
        type: "sawtooth",
        frequency: 720,
        endFrequency: 125,
        filterType: "bandpass",
        filterFrequency: 880,
        endFilterFrequency: 260,
        gain: 0.075,
        duration: 0.4,
        attack: 0.008,
        powerName: "aka"
    });
}

function playMurasakiChargeStartSound() {
    playPowerTone({
        type: "sine",
        frequency: 58,
        endFrequency: 28,
        filterType: "lowpass",
        filterFrequency: 150,
        endFilterFrequency: 75,
        gain: 0.16,
        duration: 0.85,
        attack: 0.12
    });
    playPowerTone({
        type: "triangle",
        frequency: 145,
        endFrequency: 440,
        filterType: "bandpass",
        filterFrequency: 420,
        endFilterFrequency: 1150,
        gain: 0.045,
        duration: 0.72,
        attack: 0.08
    });
}

function createMurasakiChargeVoice(frequency, endFrequency, gain, filterFrequency) {
    const context = murasakiAudioContext;
    const oscillator = context.createOscillator();
    const filter = context.createBiquadFilter();
    const envelope = context.createGain();
    const now = context.currentTime;

    oscillator.type = "sine";
    oscillator.frequency.setValueAtTime(frequency, now);
    oscillator.frequency.linearRampToValueAtTime(endFrequency, now + 4);
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(filterFrequency, now);
    filter.frequency.linearRampToValueAtTime(filterFrequency * 2.5, now + 4);
    envelope.gain.setValueAtTime(0.0001, now);
    envelope.gain.linearRampToValueAtTime(gain, now + 0.35);
    oscillator.connect(filter);
    filter.connect(envelope);
    envelope.connect(murasakiAudioOutput);

    const voice = { oscillator, filter, envelope };
    oscillator.onended = () => {
        oscillator.disconnect();
        filter.disconnect();
        envelope.disconnect();
    };
    oscillator.start(now);
    return voice;
}

function scheduleMurasakiCrackle(chargeAudio) {
    if (murasakiChargeAudio !== chargeAudio) return;
    const progress = Math.min(
        1,
        Math.max(0, (performance.now() - chargeAudio.startedAt) / 4000)
    );
    playPowerNoise({
        filterType: "highpass",
        filterFrequency: 1300 + Math.random() * 1700,
        gain: 0.018 + progress * 0.025,
        duration: 0.045 + Math.random() * 0.055
    });
    chargeAudio.crackleTimer = setTimeout(
        () => scheduleMurasakiCrackle(chargeAudio),
        260 + Math.random() * 360
    );
}

function playMurasakiChargeFullSound() {
    playPowerTone({
        type: "sawtooth",
        frequency: 230,
        endFrequency: 920,
        filterType: "lowpass",
        filterFrequency: 900,
        endFilterFrequency: 2200,
        gain: 0.065,
        duration: 0.38,
        attack: 0.025
    });
    playPowerTone({
        type: "sine",
        frequency: 76,
        endFrequency: 38,
        filterType: "lowpass",
        filterFrequency: 180,
        endFilterFrequency: 80,
        gain: 0.17,
        duration: 0.28,
        attack: 0.008
    });
}

function startMurasakiChargeSound(startedAt) {
    stopMurasakiChargeSound();
    if (!murasakiAudioContext || !murasakiAudioOutput) return;

    const chargeAudio = {
        startedAt,
        voices: [
            createMurasakiChargeVoice(42, 68, 0.075, 190),
            createMurasakiChargeVoice(112, 265, 0.028, 520)
        ],
        crackleTimer: null,
        fullTimer: null
    };
    murasakiChargeAudio = chargeAudio;
    playMurasakiChargeStartSound();
    scheduleMurasakiCrackle(chargeAudio);
    chargeAudio.fullTimer = setTimeout(() => {
        if (murasakiChargeAudio !== chargeAudio) return;
        playMurasakiChargeFullSound();
        chargeAudio.fullTimer = null;
    }, Math.max(0, 4000 - (performance.now() - startedAt)));
}

function stopMurasakiChargeSound() {
    const chargeAudio = murasakiChargeAudio;
    if (!chargeAudio) return;
    murasakiChargeAudio = null;
    clearTimeout(chargeAudio.crackleTimer);
    clearTimeout(chargeAudio.fullTimer);

    if (!murasakiAudioContext) return;
    const now = murasakiAudioContext.currentTime;
    chargeAudio.voices.forEach(({ oscillator, envelope }) => {
        envelope.gain.cancelScheduledValues(now);
        envelope.gain.setTargetAtTime(0.0001, now, 0.025);
        oscillator.stop(now + 0.12);
    });
}

function stopPowerSounds(powerName) {
    murasakiActiveSounds.forEach(sound => {
        if (powerName && sound.powerName !== powerName) return;
        const { source, nodes } = sound;
        source.stop();
        nodes.forEach(node => node.disconnect());
        murasakiActiveSounds.delete(sound);
    });
}

function stopMurasakiSounds() {
    stopMurasakiChargeSound();
    stopPowerSounds("murasaki");
}

function playMurasakiFireSound() {
    playPowerTone({
        type: "triangle",
        frequency: 92,
        endFrequency: 32,
        filterType: "lowpass",
        filterFrequency: 260,
        endFilterFrequency: 75,
        gain: 0.22,
        duration: 0.32,
        attack: 0.008
    });
    playPowerNoise({
        filterType: "lowpass",
        filterFrequency: 700,
        gain: 0.09,
        duration: 0.16
    });
    playPowerTone({
        type: "sawtooth",
        frequency: 980,
        endFrequency: 190,
        filterType: "bandpass",
        filterFrequency: 1050,
        endFilterFrequency: 360,
        gain: 0.055,
        duration: 0.46,
        attack: 0.012
    });
    [0.16, 0.32].forEach((delay, index) => {
        playPowerTone({
            type: "sine",
            frequency: 310 - index * 70,
            endFrequency: 100 - index * 20,
            filterType: "lowpass",
            filterFrequency: 520,
            endFilterFrequency: 180,
            gain: index === 0 ? 0.025 : 0.014,
            duration: 0.42,
            delay,
            attack: 0.01
        });
    });
}

function hasActiveVoicePowerEffects(now = performance.now()) {
    return (
        voiceMurasakiCharging ||
        voiceMurasakiProjectile ||
        voicePowerEffects.aoUntil > now ||
        voicePowerEffects.akaUntil > now
    );
}

function drawVoicePowerEffects(
    now,
    handHasMurasakiAnchor = false,
    drawProjectile = false
) {
    const centerX = canvas.width / 2;
    const centerY = canvas.height / 2;

    if (voicePowerEffects.aoUntil > now) {
        drawPower(centerX, centerY, "#168cff", 28, "ao");
    }
    if (voicePowerEffects.akaUntil > now) {
        drawPower(
            centerX,
            centerY,
            "#ff3030",
            28,
            "aka",
            voicePowerEffects.akaStartedAt
        );
    }
    if (
        voiceMurasakiCharging &&
        purpleCharged &&
        powers.murasaki &&
        !handHasMurasakiAnchor
    ) {
        drawPower(centerX, centerY, "#c15aff", 55, "murasaki");
    }
    if (drawProjectile && voiceMurasakiProjectile && projectile) {
        drawPurpleProjectile();
    }
}

function animateVoicePowerEffects() {
    voicePowerAnimationFrameId = null;
    if (running) return;

    const now = performance.now();
    if (!hasActiveVoicePowerEffects(now)) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    drawVoicePowerEffects(now, false, true);
    if (hasActiveVoicePowerEffects()) {
        voicePowerAnimationFrameId =
            requestAnimationFrame(animateVoicePowerEffects);
    }
}

function scheduleVoicePowerAnimation() {
    if (
        characterMode !== "GOJO" ||
        running ||
        voicePowerAnimationFrameId !== null ||
        !hasActiveVoicePowerEffects()
    ) {
        return;
    }
    voicePowerAnimationFrameId =
        requestAnimationFrame(animateVoicePowerEffects);
}

function activateVoicePower(powerName) {
    if (powerName !== "ao" && powerName !== "aka") {
        return { ok: false, message: "Unknown power." };
    }
    if (fusionState.phase !== "idle" || purpleCharged) {
        return { ok: false, message: "Power is unavailable during MURASAKI." };
    }

    const manaCost = powerName === "ao" ? AO_MANA_COST : AKA_MANA_COST;
    if (!hasEnoughMana(manaCost) || !consumeMana(manaCost)) {
        return { ok: false, message: "Not enough Mana." };
    }

    if (powerName === "ao") {
        voicePowerEffects.aoUntil = performance.now() + 850;
        playAOSound();
    } else {
        voicePowerEffects.akaStartedAt = performance.now();
        voicePowerEffects.akaUntil = voicePowerEffects.akaStartedAt + 850;
        playAKASound();
    }
    scheduleVoicePowerAnimation();
    return { ok: true, message: `${powerName.toUpperCase()} activated.` };
}

function startVoiceMurasakiCharge() {
    if (
        fusionState.phase !== "idle" ||
        purpleCharged ||
        projectile ||
        waitingForPinchRelease
    ) {
        return { ok: false, message: "MURASAKI is not ready to charge." };
    }
    if (!hasEnoughMana(MURASAKI_MANA_COST)) {
        return { ok: false, message: "Not enough Mana." };
    }

    if (!powers.murasaki) togglePower("murasaki");
    purpleCharged = true;
    voiceMurasakiCharging = true;
    murasakiChargeStartedAt = performance.now();
    startMurasakiChargeSound(murasakiChargeStartedAt);
    document.getElementById("powerStatus").textContent =
        "🟣 MURASAKI READY! รอคำสั่ง Fire";
    scheduleVoicePowerAnimation();
    return { ok: true, message: "MURASAKI charging." };
}

function releaseVoiceMurasakiCharge() {
    if (fusionState.phase !== "idle" || !purpleCharged) {
        return { ok: false, message: "No MURASAKI charge to release." };
    }

    purpleCharged = false;
    voiceMurasakiCharging = false;
    murasakiChargeStartedAt = 0;
    stopMurasakiChargeSound();
    document.getElementById("powerStatus").textContent =
        "🟣 ยกเลิกการชาร์จ MURASAKI";
    return { ok: true, message: "MURASAKI charge cancelled." };
}

function fireVoiceMurasaki() {
    if (
        fusionState.phase !== "idle" ||
        !powers.murasaki ||
        !purpleCharged ||
        projectile ||
        waitingForPinchRelease
    ) {
        return { ok: false, message: "MURASAKI is not ready to fire." };
    }
    if (!consumeMana(MURASAKI_MANA_COST)) {
        return { ok: false, message: "Not enough Mana." };
    }

    firePurple(canvas.width / 2, canvas.height / 2, true);
    return { ok: true, message: "MURASAKI fired." };
}

const panel = document.createElement("div");

Object.assign(panel.style, {
    position: "fixed",
    top: "16px",
    right: "16px",
    zIndex: "9999",
    background: "rgba(15,20,30,0.94)",
    color: "white",
    padding: "16px",
    borderRadius: "12px",
    fontFamily: "Arial",
    width: "190px"
});

panel.innerHTML = `
    <div style="font-weight:bold;margin-bottom:12px">
        GOJO TECHNIQUES
    </div>
    <button id="aoBtn" style="width:100%;padding:10px;margin-bottom:7px;background:#263e69;color:white;border:1px solid #399bff;border-radius:8px">
        🔵 AO: OFF
    </button>
    <button id="akaBtn" style="width:100%;padding:10px;margin-bottom:7px;background:#692b32;color:white;border:1px solid #ff5555;border-radius:8px">
        🔴 AKA: OFF
    </button>
    <button id="murasakiBtn" style="width:100%;padding:10px;background:#48265f;color:white;border:1px solid #b56aff;border-radius:8px">
        🟣 MURASAKI: OFF
    </button>
    <button id="sixEyesBtn" style="width:100%;padding:10px;margin-top:7px;background:#263e69;color:white;border:1px solid #9ceaff;border-radius:8px">
        👁️ SIX EYES: OFF
    </button>
    <div id="powerStatus" style="margin-top:12px;font-size:12px;color:#aaa">
        ทุกพลังปิดอยู่
    </div>
    <div id="fusionDebugStatus" style="margin-top:10px;font-size:10px;line-height:1.5;color:#bbb;white-space:pre-line">
        RIGHT HAND: NOT FOUND
        RIGHT OPEN PALM: NO
        LEFT FIST: NO
        HAND CONTACT: NO
    </div>
`;

document.body.appendChild(panel);
const fusionDebugStatus = panel.querySelector("#fusionDebugStatus");
const sixEyesButton = panel.querySelector("#sixEyesBtn");

const manaDisplay = document.createElement("div");
Object.assign(manaDisplay.style, {
    position: "fixed",
    top: "16px",
    left: "16px",
    zIndex: "9999",
    minWidth: "145px",
    boxSizing: "border-box",
    padding: "10px 12px",
    borderLeft: "2px solid #6ccfff",
    borderRadius: "6px",
    background: "rgba(10,20,35,0.72)",
    color: "#e3f5ff",
    fontFamily: "Arial",
    fontSize: "13px",
    lineHeight: "1.5",
    letterSpacing: "0.4px",
    textAlign: "left",
    textShadow: "0 0 8px rgba(70,180,255,0.35)",
    pointerEvents: "none"
});

manaDisplay.innerHTML = `
    <div id="manaValue">MANA 1000 / 1000</div>
    <div id="manaRate" style="color:#92dfff">+100 / sec</div>
    <div id="manaWarning" style="color:#ff8f9c;font-weight:bold"></div>
    <div id="sixEyesStatus" style="display:none;color:#9ceaff;font-weight:bold;margin-top:4px"></div>
    <div id="sixEyesProgress" style="display:none;color:#c4efff;font-size:11px"></div>
`;

document.body.appendChild(manaDisplay);

const manaValue = manaDisplay.querySelector("#manaValue");
const manaRate = manaDisplay.querySelector("#manaRate");
const manaWarning = manaDisplay.querySelector("#manaWarning");
const sixEyesStatus = manaDisplay.querySelector("#sixEyesStatus");
const sixEyesProgress = manaDisplay.querySelector("#sixEyesProgress");

function getManaRegenRate(now = performance.now()) {
    if (!sixEyesAwakening || !lastAwakeningMovementAt) {
        return MANA_REGEN_PER_SECOND;
    }

    const movementFade = Math.max(
        0,
        1 - (now - lastAwakeningMovementAt) / 700
    );

    return MANA_REGEN_PER_SECOND + awakeningManaBoost * movementFade;
}

function renderMana() {
    manaValue.textContent = `MANA ${Math.floor(mana)} / ${MAX_MANA}`;
    manaRate.textContent = `+${Math.round(getManaRegenRate())} / sec`;
    manaWarning.textContent = manaWarningCost > 0
        ? "NOT ENOUGH MANA"
        : "";
}

function updateMana() {
    const now = performance.now();
    const elapsed = Math.max(0, now - lastManaUpdate);
    const regenRate = getManaRegenRate(now);

    lastManaUpdate = now;
    mana = Math.min(
        MAX_MANA,
        mana + elapsed * regenRate / 1000
    );

    if (manaWarningCost > 0 && mana >= manaWarningCost) {
        manaWarningCost = 0;
    }

    renderMana();
}

function hasEnoughMana(cost) {
    updateMana();

    if (sixEyesUnlocked) {
        manaWarningCost = 0;
        renderMana();
        return true;
    }

    if (mana < cost) {
        manaWarningCost = Math.max(manaWarningCost, cost);
        renderMana();
        return false;
    }

    if (manaWarningCost > 0 && mana >= manaWarningCost) {
        manaWarningCost = 0;
    }

    renderMana();
    return true;
}

function consumeMana(cost) {
    if (!hasEnoughMana(cost)) return false;

    if (sixEyesUnlocked) return true;

    mana -= cost;
    renderMana();
    return true;
}

function renderSixEyesStatus() {
    if (!sixEyesAwakening && !sixEyesUnlocked) {
        sixEyesStatus.style.display = "none";
        sixEyesProgress.style.display = "none";
        return;
    }

    sixEyesStatus.style.display = "block";
    sixEyesProgress.style.display = "block";

    if (sixEyesUnlocked) {
        sixEyesStatus.textContent = "SIX EYES AWAKENED";
        sixEyesProgress.textContent = "SIX EYES: ACTIVE";
        return;
    }

    sixEyesStatus.textContent = "SIX EYES AWAKENING";
    sixEyesProgress.textContent =
        `LEFT ${leftAwakeningMovement.cycles}/5  ·  RIGHT ${rightAwakeningMovement.cycles}/5`;
}

updateMana();
setInterval(updateMana, 100);

function updateButton(name, id, color) {
    const button = document.getElementById(id);

    button.textContent =
        `${name}: ${powers[name.toLowerCase()] ? "ON" : "OFF"}`;

    button.style.boxShadow = powers[name.toLowerCase()]
        ? `0 0 12px ${color}`
        : "none";
}

function updateSixEyesButton() {
    sixEyesButton.textContent =
        `👁️ SIX EYES: ${sixEyesUnlocked ? "ON" : "OFF"}`;
    sixEyesButton.style.boxShadow = sixEyesUnlocked
        ? "0 0 12px #9ceaff"
        : "none";
}

function toggleSixEyes() {
    sixEyesAwakening = false;
    sixEyesUnlocked = !sixEyesUnlocked;
    manaWarningCost = 0;
    awakeningManaBoost = 0;
    lastAwakeningMovementAt = 0;
    renderSixEyesStatus();
    renderMana();
    updateSixEyesButton();
}

sixEyesButton.addEventListener("click", toggleSixEyes);
updateSixEyesButton();

function togglePower(name) {
    powers[name] = !powers[name];

    if (name === "ao" && !powers.ao) {
        aoGestureActive = false;
        aoActive = false;
    }

    if (name === "aka" && !powers.aka) {
        akaGestureActive = false;
        akaActive = false;
        akaProjectile = null;
        akaParticles = [];
    }

    if (name === "murasaki") {
        if (powers.murasaki) {
            activatePowerAudio();
        } else {
            stopMurasakiSounds();
            voiceMurasakiCharging = false;
            voiceMurasakiProjectile = false;
            purpleCharged = false;
            projectile = null;
            particles = [];
            murasakiChargeStartedAt = 0;
        murasakiChargeStartedAt = 0;
            waitingForPinchRelease = false;
            murasakiTouchActive = false;
        }
    }

    updateButton("AO", "aoBtn", "#399bff");
    updateButton("AKA", "akaBtn", "#ff5555");
    updateButton("MURASAKI", "murasakiBtn", "#b56aff");

    document.getElementById("powerStatus").textContent =
        !Object.values(powers).some(Boolean)
            ? "ทุกพลังปิดอยู่"
            : purpleCharged
                ? "🟣 มุราซากิชาร์จแล้ว! กำมือขวาเพื่อยิง"
                : "มีพลังที่เปิดใช้งาน";
}

document.getElementById("aoBtn").onclick =
    () => togglePower("ao");

document.getElementById("akaBtn").onclick =
    () => togglePower("aka");

document.getElementById("murasakiBtn").onclick =
    () => togglePower("murasaki");

const gojoModeButton = document.getElementById("gojoModeBtn");
const buddhaModeButton = document.getElementById("buddhaModeBtn");
const cosmosModeButton = document.getElementById("cosmosModeBtn");

async function selectCharacterMode(mode) {
    const changed = characterMode !== mode;
    characterMode = mode;
    gojoModeButton.setAttribute("aria-pressed", String(mode === "GOJO"));
    buddhaModeButton.setAttribute("aria-pressed", String(mode === "BUDDHA"));
    cosmosModeButton.setAttribute("aria-pressed", String(mode === "COSMOS"));

    if (changed) {
        BuddhaMode.clear();
        CosmosMode.clear();
        if (mode !== "COSMOS") CosmosMode.hideDebug();
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        video.style.visibility = "visible";
        if (voicePowerAnimationFrameId !== null) {
            cancelAnimationFrame(voicePowerAnimationFrameId);
            voicePowerAnimationFrameId = null;
        }
    }

    if (mode === "COSMOS") {
        Object.keys(powers).forEach(name => {
            if (powers[name]) togglePower(name);
        });
        if (voiceMurasakiCharging || voiceMurasakiProjectile) {
            stopMurasakiSounds();
            voiceMurasakiCharging = false;
            voiceMurasakiProjectile = false;
            purpleCharged = false;
            projectile = null;
            particles = [];
        }
        voicePowerEffects.aoUntil = 0;
        voicePowerEffects.akaUntil = 0;
        if (sixEyesUnlocked) {
            toggleSixEyes();
        } else if (sixEyesAwakening) {
            sixEyesAwakening = false;
            awakeningManaBoost = 0;
            manaWarningCost = 0;
            lastAwakeningMovementAt = 0;
            if (leftAwakeningMovement) {
                leftAwakeningMovement.direction = 0;
                leftAwakeningMovement.halfCycles = 0;
                leftAwakeningMovement.extremeY = null;
            }
            if (rightAwakeningMovement) {
                rightAwakeningMovement.direction = 0;
                rightAwakeningMovement.halfCycles = 0;
                rightAwakeningMovement.extremeY = null;
            }
            renderSixEyesStatus();
            renderMana();
            updateSixEyesButton();
        }
        statusText.textContent = "COSMOS: กำลังเตรียมระบบแยกตัวบุคคล...";
        try {
            await CosmosMode.initialize();
            if (characterMode === "COSMOS") {
                statusText.textContent = running
                    ? "COSMOS: ทำท่ามือค้าง 0.6 วินาทีเพื่อเปิด/ปิดพลัง"
                    : "COSMOS: พร้อมใช้งาน - เปิดกล้องและทำท่ามือ";
            }
        } catch (error) {
            console.error("COSMOS mode initialization failed:", error);
            CosmosMode.reportError("COSMOS initialization", error);
            if (characterMode === "COSMOS") {
                statusText.textContent = `COSMOS Error: ${error.message}`;
            }
        }
        return;
    }

    if (mode === "BUDDHA") {
        statusText.textContent = "BUDDHA: กำลังเตรียมระบบแยกพื้นหลัง...";
        try {
            await BuddhaMode.initialize();
            if (characterMode === "BUDDHA") {
                statusText.textContent = running
                    ? "BUDDHA: ทำท่ามือเพื่อเริ่มเอฟเฟกต์"
                    : "BUDDHA: พร้อมใช้งาน - เปิดกล้องและทำท่ามือ";
            }
        } catch (error) {
            console.error("BUDDHA mode initialization failed:", error);
            if (characterMode === "BUDDHA") {
                statusText.textContent = `BUDDHA Error: ${error.message}`;
            }
        }
        return;
    }

    statusText.textContent = running ? "กำลังตรวจจับมือ..." : "กำลังรอเปิดกล้อง";
    scheduleVoicePowerAnimation();
}

gojoModeButton.addEventListener("click", () => selectCharacterMode("GOJO"));
buddhaModeButton.addEventListener("click", () => selectCharacterMode("BUDDHA"));
cosmosModeButton.addEventListener("click", () => selectCharacterMode("COSMOS"));

window.addEventListener("error", event => {
    if (characterMode === "COSMOS") {
        CosmosMode.reportError(
            "Window runtime",
            event.error || event.message
        );
    }
});

window.addEventListener("unhandledrejection", event => {
    if (characterMode === "COSMOS") {
        CosmosMode.reportError("Unhandled promise", event.reason);
    }
});

const connections = [
    [0,1],[1,2],[2,3],[3,4],
    [0,5],[5,6],[6,7],[7,8],
    [5,9],[9,10],[10,11],[11,12],
    [9,13],[13,14],[14,15],[15,16],
    [13,17],[17,18],[18,19],[19,20],
    [0,17]
];

function distance(a, b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
}

function isValidHandLandmarks(landmarks) {
    return Array.isArray(landmarks) &&
        landmarks.length === 21 &&
        landmarks.every(point =>
            point &&
            Number.isFinite(point.x) &&
            Number.isFinite(point.y) &&
            Number.isFinite(point.z)
        );
}

function resetHandTrack(track) {
    track.center = null;
    track.lastAt = 0;
    track.landmarks = null;
    track.rawLandmarks = null;
}

function prepareHandLandmarks(side, landmarks, now) {
    const track = handTracks[side];
    if (!isValidHandLandmarks(landmarks)) {
        resetHandTrack(track);
        return null;
    }

    const center = getPalmCenter(landmarks);
    if (track.lastAt) {
        const elapsed = (now - track.lastAt) / 1000;
        if (elapsed > 0.25) {
            resetHandTrack(track);
            return null;
        }

        if (elapsed > 0) {
            const maxPalmJump = Math.max(0.16, elapsed * 3);
            const maxLandmarkJump = Math.max(0.22, elapsed * 4);
            const palmJump = distance(track.center, center);
            const landmarkJump = track.rawLandmarks.some((point, index) =>
                distance(point, landmarks[index]) > maxLandmarkJump
            );

            if (palmJump > maxPalmJump || landmarkJump) {
                resetHandTrack(track);
                return null;
            }
        }
    }

    const smoothed = landmarks.map((point, index) => {
        const previous = track.landmarks && track.landmarks[index];
        if (!previous) {
            return { x: point.x, y: point.y, z: point.z };
        }

        const currentWeight = 0.65;
        return {
            x: point.x * currentWeight + previous.x * (1 - currentWeight),
            y: point.y * currentWeight + previous.y * (1 - currentWeight),
            z: point.z * currentWeight + previous.z * (1 - currentWeight)
        };
    });

    track.center = center;
    track.lastAt = now;
    track.landmarks = smoothed;
    track.rawLandmarks = landmarks.map(point => ({
        x: point.x,
        y: point.y,
        z: point.z
    }));

    return smoothed;
}

function updateStableGesture(state, detected) {
    if (detected === null) {
        state.active = false;
        state.candidate = null;
        state.frames = 0;
        return false;
    }

    if (detected === state.active) {
        state.candidate = detected;
        state.frames = 0;
        return state.active;
    }

    if (state.candidate !== detected) {
        state.candidate = detected;
        state.frames = 1;
    } else {
        state.frames++;
    }

    if (state.frames >= GESTURE_CONFIRMATION_FRAMES) {
        state.active = detected;
        state.frames = 0;
    }

    return state.active;
}

function updateStablePinch(landmarks) {
    const result = { pressed: false, released: false };
    if (!landmarks) return result;

    const state = rightPinchState;
    const palmSize = distance(landmarks[0], landmarks[9]);
    if (palmSize <= 0) return result;

    const tipDistance = distance(landmarks[4], landmarks[8]);
    if (state.active) {
        if (tipDistance >= palmSize * 0.42) {
            state.releaseFrames++;
            if (state.releaseFrames >= PINCH_STABILITY_FRAMES) {
                state.active = false;
                state.releaseFrames = 0;
                result.released = true;
            }
        } else {
            state.releaseFrames = 0;
        }
        return result;
    }

    if (tipDistance <= palmSize * 0.24) {
        state.pinchFrames++;
        if (state.pinchFrames >= PINCH_STABILITY_FRAMES) {
            state.active = true;
            state.pinchFrames = 0;
            result.pressed = true;
        }
    } else {
        state.pinchFrames = 0;
    }

    return result;
}

function isFingerExtended(lm, tip, pip) {
    const wrist = lm[0];
    return distance(lm[tip], wrist) > distance(lm[pip], wrist) * 1.15;
}

function isPointing(lm) {
    return isFingerExtended(lm, 8, 6) &&
        !isFingerExtended(lm, 12, 10) &&
        !isFingerExtended(lm, 16, 14) &&
        !isFingerExtended(lm, 20, 18);
}

function isThreeFingerGesture(landmarks) {
    return landmarks &&
        isFingerExtended(landmarks, 8, 6) &&
        isFingerExtended(landmarks, 12, 10) &&
        isFingerExtended(landmarks, 16, 14) &&
        !isFingerExtended(landmarks, 4, 2) &&
        !isFingerExtended(landmarks, 20, 18);
}

function isOpenPalmWithFingersTogether(landmarks) {
    return landmarks &&
        [8, 12, 16, 20].every(tip =>
            isFingerExtended(landmarks, tip, tip - 2)
        );
}

function isClosedFist(landmarks) {
    return landmarks &&
        [[8, 6], [12, 10], [16, 14], [20, 18]]
            .every(([tip, pip]) =>
                distance(landmarks[tip], landmarks[0]) <=
                distance(landmarks[pip], landmarks[0]) * 1.25
            );
}

function getPalmCenter(landmarks) {
    return {
        x: (landmarks[0].x + landmarks[5].x + landmarks[9].x +
            landmarks[13].x + landmarks[17].x) / 5,
        y: (landmarks[0].y + landmarks[5].y + landmarks[9].y +
            landmarks[13].y + landmarks[17].y) / 5
    };
}

function isFusionGesture(leftHand, rightHand) {
    fusionContactDetected = false;
    if (leftHand && rightHand) {
        const rightPalm = getPalmCenter(rightHand);
        const averagePalmWidth = (
            Math.hypot(
                (leftHand[5].x - leftHand[17].x) * canvas.width,
                (leftHand[5].y - leftHand[17].y) * canvas.height
            ) +
            Math.hypot(
                (rightHand[5].x - rightHand[17].x) * canvas.width,
                (rightHand[5].y - rightHand[17].y) * canvas.height
            )
        ) / 2;
        let closestKnuckleDistance = Infinity;

        for (const knuckle of [5, 9, 13, 17]) {
            const point = leftHand[knuckle];
            const distanceToPalm = Math.hypot(
                (point.x - rightPalm.x) * canvas.width,
                (point.y - rightPalm.y) * canvas.height
            );
            closestKnuckleDistance = Math.min(
                closestKnuckleDistance,
                distanceToPalm
            );
        }

        fusionContactDetected = closestKnuckleDistance <= averagePalmWidth;
    }

    return isClosedFist(leftHand) &&
        isOpenPalmWithFingersTogether(rightHand) &&
        fusionContactDetected;
}

function getFusionPositions(eyePositions) {
    const eyeCenter = {
        x: (eyePositions.left.x + eyePositions.right.x) / 2,
        y: (eyePositions.left.y + eyePositions.right.y) / 2
    };
    const eyeDistance = distance(eyePositions.left, eyePositions.right);
    const center = {
        x: eyeCenter.x,
        y: eyeCenter.y + eyeDistance * 2.5
    };

    return {
        ao: { x: center.x - eyeDistance * 1.6, y: center.y },
        aka: { x: center.x + eyeDistance * 1.6, y: center.y },
        center
    };
}

function updateFusion(now, gestureHeld) {
    if (fusionState.phase === "idle") {
        if (fusionState.lockUntilRelease) {
            if (!gestureHeld) {
                fusionState.lockUntilRelease = false;
                fusionState.poseFrames = 0;
            }
            return;
        }

        if (!gestureHeld) {
            fusionState.poseFrames = 0;
            return;
        }
        fusionState.poseFrames = Math.min(
            GESTURE_CONFIRMATION_FRAMES,
            fusionState.poseFrames + 1
        );
        if (fusionState.poseFrames < GESTURE_CONFIRMATION_FRAMES) return;

        if (
            powers.ao &&
            powers.aka &&
            faceEyePositions &&
            !purpleCharged &&
            !projectile &&
            !waitingForPinchRelease &&
            hasEnoughMana(MURASAKI_MANA_COST)
        ) {
            fusionState.phase = "converge";
            fusionState.startedAt = now;
            fusionState.lockUntilRelease = true;
            fusionState.poseFrames = 0;
            fusionState.positions = getFusionPositions(faceEyePositions);
        }
        return;
    }

    if (faceEyePositions) {
        fusionState.positions = getFusionPositions(faceEyePositions);
    }

    const elapsed = now - fusionState.startedAt;
    if (
        fusionState.phase === "converge" &&
        elapsed >= FUSION_CONVERGENCE_DURATION
    ) {
        fusionState.phase = "charge";
        fusionState.startedAt = now;
        murasakiChargeStartedAt = now;
        startMurasakiChargeSound(now);
    } else if (
        fusionState.phase === "charge" &&
        elapsed >= FUSION_CHARGE_DURATION
    ) {
        const launchPosition = fusionState.positions.center;
        fusionState.phase = "idle";
        fusionState.startedAt = 0;

        if (consumeMana(MURASAKI_MANA_COST)) {
            firePurple(launchPosition.x, launchPosition.y);
            waitingForPinchRelease = false;
        } else {
            murasakiChargeStartedAt = 0;
        }
    } else if (fusionState.phase === "charge") {
        murasakiChargeStartedAt = fusionState.startedAt;
    }
}

function drawFusion(now) {
    if (fusionState.phase === "idle" || !fusionState.positions) return;

    const { ao, aka, center } = fusionState.positions;
    if (fusionState.phase === "converge") {
        const progress = Math.min(
            1,
            (now - fusionState.startedAt) / FUSION_CONVERGENCE_DURATION
        );
        const easedProgress = progress * progress * (3 - 2 * progress);
        const aoPosition = {
            x: ao.x + (center.x - ao.x) * easedProgress,
            y: ao.y + (center.y - ao.y) * easedProgress
        };
        const akaPosition = {
            x: aka.x + (center.x - aka.x) * easedProgress,
            y: aka.y + (center.y - aka.y) * easedProgress
        };

        drawPower(aoPosition.x, aoPosition.y, "#168cff", 28, "ao");
        drawPower(
            akaPosition.x, akaPosition.y, "#ff3030", 28, "aka",
            fusionState.startedAt
        );

        if (progress > 0.42) {
            const blend = easeOutCubic((progress - 0.42) / 0.58);
            const red = Math.round(130 + 125 * blend);
            const blue = Math.round(255 - 45 * blend);
            ctx.save();
            ctx.globalCompositeOperation = "lighter";
            const mix = ctx.createRadialGradient(
                center.x, center.y, 2,
                center.x, center.y, 38 + blend * 26
            );
            mix.addColorStop(0, `rgba(255,235,255,${blend * 0.95})`);
            mix.addColorStop(0.35, `rgba(${red},70,${blue},${blend * 0.82})`);
            mix.addColorStop(1, "rgba(120,40,255,0)");
            ctx.fillStyle = mix;
            ctx.beginPath();
            ctx.arc(center.x, center.y, 38 + blend * 26, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
        }
    } else {
        drawPower(center.x, center.y, "#c15aff", 55, "murasaki");
    }
}

function createAwakeningMovement(y) {
    return {
        extremeY: y,
        direction: 0,
        halfCycles: 0,
        cycles: 0
    };
}

function updateAwakeningMovement(movement, y) {
    const minimumSwing = 0.06;

    if (movement.extremeY === null) {
        movement.extremeY = y;
        return false;
    }

    if (movement.direction === 0) {
        const initialDelta = y - movement.extremeY;
        if (Math.abs(initialDelta) < minimumSwing) return false;

        movement.direction = initialDelta < 0 ? -1 : 1;
        movement.extremeY = y;
        movement.halfCycles = 1;
        return true;
    }

    if (movement.direction < 0) {
        if (y < movement.extremeY) {
            movement.extremeY = y;
            return false;
        }
        if (y - movement.extremeY < minimumSwing) return false;
        movement.direction = 1;
    } else {
        if (y > movement.extremeY) {
            movement.extremeY = y;
            return false;
        }
        if (movement.extremeY - y < minimumSwing) return false;
        movement.direction = -1;
    }

    movement.extremeY = y;
    movement.halfCycles++;

    if (movement.halfCycles >= 2) {
        movement.cycles = Math.min(5, movement.cycles + 1);
        movement.halfCycles = 0;
    }

    return true;
}

function beginSixEyesAwakening(leftHand, rightHand) {
    sixEyesAwakening = true;
    leftAwakeningMovement = createAwakeningMovement(leftHand[0].y);
    rightAwakeningMovement = createAwakeningMovement(rightHand[0].y);
    lastAwakeningMovementAt = 0;
    awakeningManaBoost = 0;
    renderSixEyesStatus();
    renderMana();
}

function updateClapDetection(leftHand, rightHand, now) {
    if (!leftHand || !rightHand || sixEyesAwakening || sixEyesUnlocked) {
        previousPalmDistance = null;
        previousPalmSampleAt = 0;
        return;
    }

    const leftCenter = getPalmCenter(leftHand);
    const rightCenter = getPalmCenter(rightHand);
    const currentDistance = distance(leftCenter, rightCenter);
    const averagePalmWidth = (
        distance(leftHand[5], leftHand[17]) +
        distance(rightHand[5], rightHand[17])
    ) / 2;
    const closeThreshold = averagePalmWidth * 1.25;
    const separationThreshold = closeThreshold * 1.6;

    if (!clapArmed && currentDistance >= separationThreshold) {
        clapArmed = true;
    }

    const elapsed = now - previousPalmSampleAt;
    const approachDistance =
        previousPalmDistance === null
            ? 0
            : previousPalmDistance - currentDistance;
    const approachSpeed =
        elapsed > 0 && elapsed <= 250
            ? approachDistance / (elapsed / 1000)
            : 0;
    const handsClapped =
        clapArmed &&
        previousPalmDistance !== null &&
        previousPalmDistance > closeThreshold &&
        currentDistance <= closeThreshold &&
        approachDistance >= closeThreshold * 0.12 &&
        approachSpeed >= 0.3;

    if (handsClapped) {
        clapArmed = false;
        beginSixEyesAwakening(leftHand, rightHand);
    }

    previousPalmDistance = currentDistance;
    previousPalmSampleAt = now;
}

function recordAwakeningMovement(now, movementCount) {
    lastAwakeningMovementAt = now;
    awakeningManaBoost = Math.min(
        500,
        awakeningManaBoost + movementCount * 80
    );
}

function unlockSixEyes() {
    sixEyesAwakening = false;
    sixEyesUnlocked = true;
    manaWarningCost = 0;
    awakeningManaBoost = 0;
    lastAwakeningMovementAt = 0;
    renderSixEyesStatus();
    renderMana();
    updateSixEyesButton();
}

function getFaceEyePositions(faceLandmarks) {
    if (!Array.isArray(faceLandmarks) || faceLandmarks.length < 387) {
        return null;
    }

    const getAverage = indices => {
        const points = indices.map(index => faceLandmarks[index]);
        if (points.some(point => !point)) return null;

        return {
            x: points.reduce((sum, point) => sum + point.x, 0) / points.length * canvas.width,
            y: points.reduce((sum, point) => sum + point.y, 0) / points.length * canvas.height
        };
    };

    const leftEye = getAverage([33, 133, 159, 145]);
    const rightEye = getAverage([263, 362, 386, 374]);

    if (!leftEye || !rightEye) return null;

    return { left: leftEye, right: rightEye };
}

function drawSixEyesEffect() {
    if (!faceEyePositions) return;

    const leftEye = faceEyePositions.left;
    const rightEye = faceEyePositions.right;
    const eyeWidth = Math.max(
        10,
        Math.min(
            canvas.width * 0.055,
            distance(leftEye, rightEye) * 0.32
        )
    );
    const pulse = 0.7 + 0.3 * (0.5 + 0.5 * Math.sin(performance.now() * 0.004));

    ctx.save();
    ctx.globalCompositeOperation = "lighter";

    for (let i = 0; i < 2; i++) {
        const eye = i === 0 ? leftEye : rightEye;
        const x = eye.x;
        const centerY = eye.y;

        ctx.shadowBlur = 20;
        ctx.shadowColor = "#39bfff";
        ctx.fillStyle = `rgba(90,210,255,${pulse * 0.22})`;
        ctx.beginPath();
        ctx.moveTo(x - eyeWidth, centerY);
        ctx.quadraticCurveTo(x, centerY - eyeWidth * 0.55, x + eyeWidth, centerY);
        ctx.quadraticCurveTo(x, centerY + eyeWidth * 0.55, x - eyeWidth, centerY);
        ctx.fill();

        ctx.strokeStyle = `rgba(165,240,255,${pulse * 0.9})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x - eyeWidth, centerY);
        ctx.quadraticCurveTo(x, centerY - eyeWidth * 0.55, x + eyeWidth, centerY);
        ctx.quadraticCurveTo(x, centerY + eyeWidth * 0.55, x - eyeWidth, centerY);
        ctx.stroke();

        const iris = ctx.createRadialGradient(
            x, centerY, 1,
            x, centerY, eyeWidth * 0.32
        );
        iris.addColorStop(0, "#ffffff");
        iris.addColorStop(0.35, "#9ceeff");
        iris.addColorStop(1, "rgba(40,155,255,0)");
        ctx.fillStyle = iris;
        ctx.beginPath();
        ctx.arc(x, centerY, eyeWidth * 0.32, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = `rgba(5,35,85,${pulse * 0.9})`;
        ctx.beginPath();
        ctx.ellipse(x, centerY, eyeWidth * 0.07, eyeWidth * 0.23, 0, 0, Math.PI * 2);
        ctx.fill();
    }

    ctx.restore();
}

function drawLightning(x, y, angle, length, color, phase, branches = false) {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.4;
    ctx.shadowBlur = 10;
    ctx.shadowColor = color;

    const bend = Math.sin(phase) * length * 0.12;
    ctx.beginPath();
    ctx.moveTo(length * 0.22, 0);
    ctx.lineTo(length * 0.43, bend);
    ctx.lineTo(length * 0.58, -bend * 0.75);
    ctx.lineTo(length * 0.76, bend * 0.6);
    ctx.lineTo(length, 0);
    ctx.stroke();

    if (branches) {
        ctx.beginPath();
        ctx.moveTo(length * 0.58, -bend * 0.75);
        ctx.lineTo(length * 0.7, -length * 0.22 - bend);
        ctx.lineTo(length * 0.88, -length * 0.28);
        ctx.stroke();
    }

    ctx.restore();
}

function getConvergenceTrailPoint(trail, progress, x, y, baseRadius, age) {
    const angle = trail.angle +
        trail.curve * Math.sin(progress * Math.PI) +
        trail.spin * age / 1000;
    const radius = trail.burst
        ? baseRadius * (0.08 + 0.92 * Math.sin(progress * Math.PI))
        : baseRadius * (1 - progress);

    return {
        x: x + Math.cos(angle) * radius,
        y: y + Math.sin(angle) * radius * 0.72
    };
}

function drawConvergenceTrails(streamName, x, y, size, type, now, intensity = 1) {
    const stream = convergenceTrailStreams[streamName];
    const colors = CONVERGENCE_TRAIL_COLORS[type];
    const maxTrails = 22;

    let liveCount = 0;
    for (const trail of stream.items) {
        if (now - trail.startedAt < trail.duration) {
            stream.items[liveCount++] = trail;
        }
    }
    stream.items.length = liveCount;

    if (now >= stream.nextEmissionAt) {
        for (let i = 0; i < 2 && stream.items.length < maxTrails; i++) {
            stream.items.push({
                startedAt: now,
                duration: (430 + Math.random() * 280) / (0.85 + intensity * 0.15),
                angle: Math.random() * Math.PI * 2,
                curve: (Math.random() - 0.5) * (type === "murasaki" ? 2.2 : 1.1),
                spin: (Math.random() - 0.5) * 1.8,
                length: 2.1 + Math.random() * 1.8,
                tail: 0.1 + Math.random() * 0.18,
                width: 1 + Math.random() * 1.6,
                color: colors[Math.random() < 0.2 ? 1 : Math.random() < 0.5 ? 0 : 2],
                burst: type === "aka" && Math.random() < 0.28
            });
        }
        stream.nextEmissionAt = now + Math.max(32, 72 / intensity);
    }

    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    ctx.lineCap = "round";

    stream.items.forEach(trail => {
        const age = now - trail.startedAt;
        const progress = age / trail.duration;
        const fade = Math.min(1, age / 75, (1 - progress) * 5);
        const intensityGain = Math.min(1, 0.75 + intensity * 0.18);
        const baseRadius = size * trail.length;
        const tailProgress = Math.max(0, progress - trail.tail);
        const tail = getConvergenceTrailPoint(
            trail, tailProgress, x, y, baseRadius, age
        );
        const control = getConvergenceTrailPoint(
            trail, (tailProgress + progress) / 2, x, y, baseRadius, age
        );
        const head = getConvergenceTrailPoint(
            trail, progress, x, y, baseRadius, age
        );

        ctx.globalAlpha = fade * intensityGain;
        ctx.strokeStyle = trail.color;
        ctx.lineWidth = trail.width * (0.85 + intensity * 0.15);
        ctx.shadowBlur = 7 + trail.width * 3;
        ctx.shadowColor = trail.color;
        ctx.beginPath();
        ctx.moveTo(tail.x, tail.y);
        ctx.quadraticCurveTo(control.x, control.y, head.x, head.y);
        ctx.stroke();

        ctx.globalAlpha = fade;
        ctx.fillStyle = trail.color;
        ctx.shadowBlur = 10;
        ctx.beginPath();
        ctx.arc(head.x, head.y, 1.2 + trail.width * 0.65, 0, Math.PI * 2);
        ctx.fill();
    });

    ctx.restore();
}

function easeOutCubic(value) {
    return 1 - Math.pow(1 - value, 3);
}

function getSmoothedPowerPosition(type, x, y, now) {
    const previous = powerVisualPositions[type];
    if (!previous) {
        powerVisualPositions[type] = { x, y, at: now };
        return { x, y };
    }

    const deltaTime = Math.min(0.05, Math.max(0, (now - previous.at) / 1000));
    const blend = 1 - Math.exp(-12 * deltaTime);
    const smoothed = {
        x: previous.x + (x - previous.x) * blend,
        y: previous.y + (y - previous.y) * blend
    };
    powerVisualPositions[type] = { x: smoothed.x, y: smoothed.y, at: now };
    return smoothed;
}

function drawPower(x, y, color, size, type, startedAt = 0, now = performance.now()) {
    const position = getSmoothedPowerPosition(type, x, y, now);
    x = position.x;
    y = position.y;

    const seconds = now / 1000;
    const pulse = 0.94 + 0.06 * Math.sin(seconds * 7);
    const isBlue = type === "ao";
    const isRed = type === "aka";

    ctx.save();
    ctx.globalCompositeOperation = "lighter";

    if (isBlue || isRed) {
        const coreColor = isBlue ? "#58cfff" : "#ff4545";
        const auraColor = isBlue ? "30,145,255" : "255,45,45";
        const highlightColor = isBlue ? "210,246,255" : "255,205,195";
        const auraRadius = size * 1.18;

        const aura = ctx.createRadialGradient(x, y, size * 0.12, x, y, auraRadius);
        aura.addColorStop(0, `rgba(255,255,255,${0.9 * pulse})`);
        aura.addColorStop(0.2, `rgba(${highlightColor === "210,246,255" ? "210,246,255" : "255,205,195"},${0.78 * pulse})`);
        aura.addColorStop(0.48, `rgba(${auraColor},${0.6 * pulse})`);
        aura.addColorStop(1, `rgba(${auraColor},0)`);
        ctx.fillStyle = aura;
        ctx.beginPath();
        ctx.arc(x, y, auraRadius, 0, Math.PI * 2);
        ctx.fill();

        for (let i = 0; i < 6; i++) {
            const phase = (seconds * 0.7 + i / 6) % 1;
            const angle = i * Math.PI / 3 + seconds * (i % 2 ? -0.35 : 0.35);
            const radius = size * (0.3 + phase * 0.95);
            ctx.fillStyle = i % 3 === 0
                ? `rgba(255,255,255,${(1 - phase) * 0.9})`
                : `rgba(${highlightColor},${(1 - phase) * 0.72})`;
            ctx.shadowBlur = 8;
            ctx.shadowColor = coreColor;
            ctx.beginPath();
            ctx.arc(
                x + Math.cos(angle) * radius,
                y + Math.sin(angle) * radius,
                0.7 + (1 - phase) * 1.25,
                0,
                Math.PI * 2
            );
            ctx.fill();
        }

        const core = ctx.createRadialGradient(
            x - size * 0.12,
            y - size * 0.12,
            1,
            x,
            y,
            size * 1.08
        );
        core.addColorStop(0, "#ffffff");
        core.addColorStop(0.24, isBlue ? "#d2f6ff" : "#ffdcd5");
        core.addColorStop(0.62, coreColor);
        core.addColorStop(1, `rgba(${auraColor},0)`);
        ctx.fillStyle = core;
        ctx.shadowBlur = 18;
        ctx.shadowColor = coreColor;
        ctx.beginPath();
        ctx.arc(x, y, size * 1.08, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
        return;
    }

    if (type === "murasaki") {
        const charge = murasakiChargeStartedAt
            ? Math.min(1, Math.max(0, (now - murasakiChargeStartedAt) / 2400))
            : 0.55;
        const chargeEase = easeOutCubic(charge);
        const coreSize = size * (1.23 + chargeEase * 0.18);
        const ringProgress = (seconds * 0.28) % 1;

        const aura = ctx.createRadialGradient(x, y, coreSize * 0.15, x, y, size * (1.7 + chargeEase * 0.45));
        aura.addColorStop(0, `rgba(255,255,255,${0.92 * pulse})`);
        aura.addColorStop(0.16, `rgba(236,205,255,${0.86 * pulse})`);
        aura.addColorStop(0.42, `rgba(174,78,255,${0.68 * pulse})`);
        aura.addColorStop(1, "rgba(90,0,190,0)");
        ctx.fillStyle = aura;
        ctx.beginPath();
        ctx.arc(x, y, size * (1.7 + chargeEase * 0.45), 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = `rgba(226,190,255,${0.72 + chargeEase * 0.2})`;
        ctx.lineWidth = 1.2;
        ctx.shadowBlur = 12;
        ctx.shadowColor = "#b44aff";
        ctx.beginPath();
        ctx.arc(x, y, size * (1.05 + ringProgress * 1.45), 0, Math.PI * 2);
        ctx.stroke();

        if (charge > 0.72) {
            const rayAlpha = ((charge - 0.72) / 0.28) * 0.78;
            for (let i = 0; i < 8; i++) {
                const angle = i * Math.PI * 2 / 8 + seconds * 0.08;
                const inner = coreSize * 0.95;
                const outer = size * (1.7 + chargeEase * 0.7);
                ctx.strokeStyle = i % 2
                    ? `rgba(205,145,255,${rayAlpha})`
                    : `rgba(250,220,255,${rayAlpha})`;
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(x + Math.cos(angle) * inner, y + Math.sin(angle) * inner);
                ctx.lineTo(x + Math.cos(angle) * outer, y + Math.sin(angle) * outer);
                ctx.stroke();
            }
        }

        const core = ctx.createRadialGradient(
            x - coreSize * 0.16,
            y - coreSize * 0.16,
            1,
            x,
            y,
            coreSize
        );
        core.addColorStop(0, "#ffffff");
        core.addColorStop(0.26, "#f4e3ff");
        core.addColorStop(0.58, "#bb67ff");
        core.addColorStop(0.82, "#7b19db");
        core.addColorStop(1, "rgba(90,0,190,0)");
        ctx.fillStyle = core;
        ctx.shadowBlur = 22;
        ctx.shadowColor = "#c36aff";
        ctx.beginPath();
        ctx.arc(x, y, coreSize, 0, Math.PI * 2);
        ctx.fill();
    }

    ctx.restore();
}

// เริ่มยิงมุราซากิ
function firePurple(x, y, voiceTriggered = false) {
    const chargeLevel = murasakiChargeStartedAt
        ? Math.min(1, Math.max(0, (performance.now() - murasakiChargeStartedAt) / 2400))
        : 0;

    stopMurasakiChargeSound();
    playMurasakiFireSound();
    voiceMurasakiCharging = false;
    voiceMurasakiProjectile = voiceTriggered;

    projectile = {
        x,
        y,
        start: performance.now(),
        duration: 850,
        chargeLevel
    };

    particles = [];

    for (let i = 0; i < 18; i++) {
        const angle = Math.random() * Math.PI * 2;
        const speed = 0.5 + Math.random() * 3;

        particles.push({
            angle,
            speed,
            size: 1 + Math.random() * 4,
            offset: Math.random() * 40,
            orbit: 0.82 + Math.random() * 0.65,
            dark: Math.random() < 0.28
        });
    }

    murasakiChargeStartedAt = 0;
    purpleCharged = false;
    waitingForPinchRelease = true;

    document.getElementById("powerStatus").textContent =
        "💥 MURASAKI FIRED! แยกนิ้วก่อนชาร์จใหม่";
    scheduleVoicePowerAnimation();
}

// วาดลูกพลังที่พุ่งเข้าหากล้อง
function drawPurpleProjectile() {
    if (!projectile) return;

    const now = performance.now();
    const elapsed = now - projectile.start;
    const progress = elapsed / projectile.duration;
    if (progress >= 1) {
        projectile = null;
        particles = [];
        voiceMurasakiProjectile = false;
        return;
    }

    const { x, y } = projectile;
    const chargeLevel = projectile.chargeLevel || 0;
    const flashIn = easeOutCubic(Math.min(1, elapsed / 180));
    const fadeOut = 1 - easeOutCubic(Math.max(0, (progress - 0.58) / 0.42));
    const alpha = Math.max(0, fadeOut);
    const radius = 48 + chargeLevel * 18;

    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    if (elapsed < 260) {
        const flashProgress = elapsed / 260;
        const flashRadius = radius * (1.35 + flashIn * 2.25);
        const flash = ctx.createRadialGradient(x, y, 1, x, y, flashRadius);
        flash.addColorStop(0, `rgba(255,255,255,${(1 - flashProgress) * 0.95})`);
        flash.addColorStop(0.18, `rgba(236,205,255,${(1 - flashProgress) * 0.82})`);
        flash.addColorStop(0.48, `rgba(178,72,255,${(1 - flashProgress) * 0.68})`);
        flash.addColorStop(1, "rgba(110,0,255,0)");
        ctx.fillStyle = flash;
        ctx.beginPath();
        ctx.arc(x, y, flashRadius, 0, Math.PI * 2);
        ctx.fill();
    }

    const aura = ctx.createRadialGradient(x, y, 2, x, y, radius * 2.25);
    aura.addColorStop(0, `rgba(255,255,255,${alpha})`);
    aura.addColorStop(0.16, `rgba(225,190,255,${alpha * 0.92})`);
    aura.addColorStop(0.46, `rgba(155,45,255,${alpha * 0.7})`);
    aura.addColorStop(1, "rgba(90,0,255,0)");
    ctx.fillStyle = aura;
    ctx.beginPath();
    ctx.arc(x, y, radius * 2.25, 0, Math.PI * 2);
    ctx.fill();

    const ringProgress = easeOutCubic(Math.min(1, elapsed / 520));
    const ringRadius = radius * (1.05 + ringProgress * 1.9);
    ctx.strokeStyle = `rgba(224,188,255,${alpha * (1 - ringProgress * 0.35)})`;
    ctx.lineWidth = Math.max(1, 2.2 * (1 - ringProgress) + 0.6);
    ctx.shadowBlur = 16;
    ctx.shadowColor = "#b44aff";
    ctx.beginPath();
    ctx.arc(x, y, ringRadius, 0, Math.PI * 2);
    ctx.stroke();

    if (elapsed > 160) {
        const rayAlpha = Math.min(0.82, (elapsed - 160) / 220) * alpha;
        for (let i = 0; i < 10; i++) {
            const angle = i * Math.PI * 2 / 10 + progress * 0.12;
            const inner = radius * 1.05;
            const outer = radius * (1.45 + ((i % 3) * 0.16));
            ctx.strokeStyle = i % 2
                ? `rgba(210,145,255,${rayAlpha})`
                : `rgba(250,220,255,${rayAlpha})`;
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(x + Math.cos(angle) * inner, y + Math.sin(angle) * inner);
            ctx.lineTo(x + Math.cos(angle) * outer, y + Math.sin(angle) * outer);
            ctx.stroke();
        }
    }

    const coreSize = radius * (0.96 + chargeLevel * 0.21);
    const core = ctx.createRadialGradient(
        x - coreSize * 0.14,
        y - coreSize * 0.14,
        1,
        x,
        y,
        coreSize
    );
    core.addColorStop(0, `rgba(255,255,255,${alpha})`);
    core.addColorStop(0.24, `rgba(244,222,255,${alpha})`);
    core.addColorStop(0.58, `rgba(181,82,255,${alpha})`);
    core.addColorStop(0.84, `rgba(112,20,210,${alpha * 0.9})`);
    core.addColorStop(1, "rgba(80,0,180,0)");
    ctx.fillStyle = core;
    ctx.shadowBlur = 28;
    ctx.shadowColor = "#c36aff";
    ctx.beginPath();
    ctx.arc(x, y, coreSize, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
}

function fireAKA(x, y) {
    playAKAFireSound();

    akaProjectile = {
        x,
        y,
        start: performance.now(),
        duration: 850
    };

    akaParticles = [];

    for (let i = 0; i < 16; i++) {
        akaParticles.push({
            angle: Math.random() * Math.PI * 2,
            speed: 0.6 + Math.random() * 2.5,
            size: 1 + Math.random() * 3,
            orbit: 0.78 + Math.random() * 0.65
        });
    }

    akaWaitingForPinchRelease = true;
}

function drawAKAProjectile() {
    if (!akaProjectile) return;

    const elapsed = performance.now() - akaProjectile.start;
    const progress = elapsed / akaProjectile.duration;

    if (progress >= 1) {
        akaProjectile = null;
        akaParticles = [];
        return;
    }

    const { x, y } = akaProjectile;
    const radius = 16 + progress * 112;
    const alpha = Math.max(0, 1 - progress * 0.68);

    ctx.save();
    ctx.globalCompositeOperation = "lighter";

    if (elapsed < 160) {
        const flashProgress = elapsed / 160;
        const flashRadius = radius * (2 + flashProgress);
        const flash = ctx.createRadialGradient(x, y, 1, x, y, flashRadius);
        flash.addColorStop(0, `rgba(255,255,255,${(1 - flashProgress) * 0.8})`);
        flash.addColorStop(0.25, `rgba(255,100,90,${(1 - flashProgress) * 0.7})`);
        flash.addColorStop(1, "rgba(255,20,15,0)");
        ctx.fillStyle = flash;
        ctx.beginPath();
        ctx.arc(x, y, flashRadius, 0, Math.PI * 2);
        ctx.fill();
    }

    for (let i = 0; i < 2; i++) {
        const waveProgress = (elapsed - i * 120) / 600;
        if (waveProgress < 0 || waveProgress >= 1) continue;

        ctx.strokeStyle =
            `rgba(255,75,55,${(1 - waveProgress) * 0.8})`;
        ctx.lineWidth = 2.5 * (1 - waveProgress) + 0.5;
        ctx.shadowBlur = 14;
        ctx.shadowColor = "#ff3025";
        ctx.beginPath();
        ctx.arc(x, y, 18 + waveProgress * radius * 3, 0, Math.PI * 2);
        ctx.stroke();
    }

    const aura = ctx.createRadialGradient(x, y, 2, x, y, radius * 2.6);
    aura.addColorStop(0, `rgba(255,255,255,${alpha})`);
    aura.addColorStop(0.18, `rgba(255,125,110,${alpha * 0.95})`);
    aura.addColorStop(0.48, `rgba(255,35,25,${alpha * 0.72})`);
    aura.addColorStop(1, "rgba(150,0,0,0)");
    ctx.fillStyle = aura;
    ctx.beginPath();
    ctx.arc(x, y, radius * 2.6, 0, Math.PI * 2);
    ctx.fill();

    for (let i = 0; i < 2; i++) {
        ctx.save();
        ctx.translate(x, y);
        ctx.rotate(progress * (i % 2 ? -4.5 : 4) + i * 1.1);
        ctx.strokeStyle = i % 2
            ? `rgba(255,65,45,${alpha * 0.75})`
            : `rgba(255,220,210,${alpha * 0.85})`;
        ctx.lineWidth = 1.5 + i;
        ctx.shadowBlur = 16;
        ctx.shadowColor = "#ff3025";
        ctx.beginPath();
        ctx.ellipse(
            0, 0,
            radius * (1 + i * 0.24),
            radius * (0.34 + i * 0.12),
            0, 0, Math.PI * 2
        );
        ctx.stroke();
        ctx.restore();
    }

    const coreRadius = radius * 1.5;
    const core = ctx.createRadialGradient(
        x - coreRadius * 0.2, y - coreRadius * 0.22, 1,
        x, y, coreRadius
    );
    core.addColorStop(0, "#ffffff");
    core.addColorStop(0.26, "#ffe2dc");
    core.addColorStop(0.56, "#ff4b3d");
    core.addColorStop(0.82, "#c50008");
    core.addColorStop(1, "rgba(90,0,0,0)");
    ctx.fillStyle = core;
    ctx.shadowBlur = 28;
    ctx.shadowColor = "#ff3025";
    ctx.beginPath();
    ctx.arc(x, y, coreRadius, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = `rgba(255,225,215,${alpha * 0.8})`;
    ctx.lineWidth = Math.max(1, radius * 0.025);
    ctx.beginPath();
    ctx.arc(
        x - radius * 0.08, y - radius * 0.08,
        radius * 0.86, -Math.PI * 0.8, Math.PI * 0.12
    );
    ctx.stroke();

    for (let i = 0; i < 7; i++) {
        const angle = i * Math.PI * 2 / 7 + progress * 5;
        const flicker = 0.45 + 0.55 * Math.sin(elapsed * 0.019 + i * 2.4);
        const inner = radius * 1.08;
        const outer = radius * (1.4 + flicker * 0.65);

        ctx.strokeStyle = `rgba(255,${Math.floor(75 + flicker * 130)},${Math.floor(55 + flicker * 120)},${alpha * 0.8})`;
        ctx.lineWidth = 1 + flicker;
        ctx.beginPath();
        ctx.moveTo(x + Math.cos(angle) * inner, y + Math.sin(angle) * inner);
        ctx.lineTo(x + Math.cos(angle) * outer, y + Math.sin(angle) * outer);
        ctx.stroke();

    }

    akaParticles.forEach(p => {
        const angle = p.angle + elapsed * p.speed * 0.0018;
        const orbitRadius = radius * p.orbit;
        const px = x + Math.cos(angle) * orbitRadius;
        const py = y + Math.sin(angle) * orbitRadius * 0.72;

        ctx.fillStyle = `rgba(255,${Math.floor(45 + p.size * 35)},${Math.floor(35 + p.size * 25)},${alpha})`;
        ctx.shadowBlur = 10;
        ctx.shadowColor = "#ff3025";
        ctx.beginPath();
        ctx.arc(px, py, p.size * (1 - progress * 0.35), 0, Math.PI * 2);
        ctx.fill();
    });

    ctx.restore();
}

async function startCamera() {
    if (running || cameraStartAttempt) return;

    activatePowerAudio();

    const attempt = {};
    cameraStartAttempt = attempt;

    try {
        statusText.textContent = "กำลังโหลดระบบตรวจจับ...";

        if (!detector) {
            const vision = await FilesetResolver.forVisionTasks(
                "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
            );
            if (cameraStartAttempt !== attempt) return;

            detector = await HandLandmarker.createFromOptions(vision, {
                baseOptions: {
                    modelAssetPath:
                        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
                    delegate: "GPU"
                },
                runningMode: "VIDEO",
                numHands: 2,
                minHandDetectionConfidence: 0.6,
                minHandPresenceConfidence: 0.6,
                minTrackingConfidence: 0.6
            });

            try {
                faceDetector = await FaceLandmarker.createFromOptions(vision, {
                    baseOptions: {
                        modelAssetPath:
                            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                        delegate: "GPU"
                    },
                    runningMode: "VIDEO",
                    numFaces: 1,
                    minFaceDetectionConfidence: 0.5,
                    minFacePresenceConfidence: 0.5,
                    minTrackingConfidence: 0.5,
                    outputFaceBlendshapes: false,
                    outputFacialTransformationMatrixes: false
                });
                faceLandmarkerError = null;
            } catch (faceError) {
                faceDetector = null;
                faceLandmarkerError = faceError.message;
                if (characterMode === "COSMOS") {
                    CosmosMode.reportError("Face Landmarker initialization", faceError);
                }
                console.error("Face Landmarker initialization failed:", faceError);
            }

        }
        if (cameraStartAttempt !== attempt) return;

        const cameraStream = await navigator.mediaDevices.getUserMedia({
            video: true,
            audio: false
        });
        if (cameraStartAttempt !== attempt) {
            cameraStream.getTracks().forEach(track => track.stop());
            return;
        }

        stream = cameraStream;
        video.srcObject = stream;
        await video.play();
        if (cameraStartAttempt !== attempt) return;

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        lastVideoTime = -1;

        running = true;
        statusText.textContent = "กำลังตรวจจับมือ...";

        detectHands();

    } catch (error) {
        if (cameraStartAttempt !== attempt) return;

        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            stream = null;
        }
        video.srcObject = null;
        running = false;
        statusText.textContent = "Error: " + error.message;
        if (characterMode === "COSMOS") {
            CosmosMode.reportError("Camera or detector startup", error);
        }
        console.error(error);
    } finally {
        if (cameraStartAttempt === attempt) {
            cameraStartAttempt = null;
        }
    }
}

function detectHands() {
    if (!running) return;

    if (
        video.readyState >= 2 &&
        video.currentTime !== lastVideoTime
    ) {
        lastVideoTime = video.currentTime;
        const frameNow = performance.now();
        visualFrameTime = frameNow;
        let results;
        try {
            results = detector.detectForVideo(video, frameNow);
        } catch (error) {
            if (characterMode !== "COSMOS") throw error;
            CosmosMode.reportError("Hand Landmarker detection", error);
            statusText.textContent = `COSMOS Error: ${error.message}`;
            video.style.visibility = "visible";
            animationFrameId = requestAnimationFrame(detectHands);
            return;
        }
        let detectedFaceLandmarks = null;

        if ((characterMode === "GOJO" || characterMode === "COSMOS") && faceDetector) {
            try {
                const faceResults = faceDetector.detectForVideo(video, frameNow);
                detectedFaceLandmarks = Array.isArray(faceResults?.faceLandmarks)
                    ? faceResults.faceLandmarks[0]
                    : null;
                faceLandmarkerError = null;
                faceEyePositions = detectedFaceLandmarks
                    ? getFaceEyePositions(detectedFaceLandmarks)
                    : null;
            } catch (faceError) {
                faceEyePositions = null;
                faceLandmarkerError = faceError.message;
                if (characterMode === "COSMOS") {
                    CosmosMode.reportError("Face Landmarker detection", faceError);
                }
                console.error("Face Landmarker detection failed:", faceError);
            }
        } else {
            faceEyePositions = null;
        }

        ctx.clearRect(0, 0, canvas.width, canvas.height);

        const hands = Array.isArray(results?.landmarks)
            ? results.landmarks
            : [];
        const handednesses = Array.isArray(results?.handednesses)
            ? results.handednesses
            : [];
        const candidates = { left: null, right: null };

        hands.forEach((landmarks, index) => {
            if (!isValidHandLandmarks(landmarks)) return;

            const handedness = handednesses[index]?.[0];
            if (
                !handedness ||
                !Number.isFinite(handedness.score) ||
                handedness.score < 0.55
            ) {
                return;
            }

            const side = handedness.categoryName === "Left"
                ? "left"
                : handedness.categoryName === "Right"
                    ? "right"
                    : null;
            if (!side) return;

            if (!candidates[side] || handedness.score > candidates[side].score) {
                candidates[side] = {
                    landmarks,
                    score: handedness.score
                };
            }
        });

        let leftHand = candidates.left
            ? prepareHandLandmarks("left", candidates.left.landmarks, frameNow)
            : null;
        let rightHand = candidates.right
            ? prepareHandLandmarks("right", candidates.right.landmarks, frameNow)
            : null;

        if (!candidates.left) resetHandTrack(handTracks.left);
        if (!candidates.right) resetHandTrack(handTracks.right);

        const visibleHands = [leftHand, rightHand].filter(Boolean);
        handCount.textContent = "ตรวจพบมือ: " + visibleHands.length;

        if (characterMode === "BUDDHA") {
            BuddhaMode.render({
                video,
                ctx,
                canvas,
                hands: visibleHands,
                now: frameNow
            });
            animationFrameId = requestAnimationFrame(detectHands);
            return;
        }
        if (characterMode === "COSMOS") {
            let cosmosState;
            try {
                cosmosState = CosmosMode.render({
                    video,
                    ctx,
                    canvas,
                    hands: visibleHands,
                    handLabels: [
                        ...(leftHand ? ["ซ้าย"] : []),
                        ...(rightHand ? ["ขวา"] : [])
                    ],
                    rawHandCount: hands.length,
                    faceLandmarks: detectedFaceLandmarks,
                    faceModelReady: Boolean(faceDetector),
                    faceError: faceLandmarkerError,
                    now: frameNow
                });
            } catch (error) {
                CosmosMode.reportError("COSMOS rendering", error);
                statusText.textContent = `COSMOS Error: ${error.message}`;
                video.style.visibility = "visible";
                animationFrameId = requestAnimationFrame(detectHands);
                return;
            }
            if (cosmosState === "face-missing") {
                statusText.textContent = faceDetector
                    ? "COSMOS: กำลังรอ Face Landmarker ตรวจพบใบหน้า"
                    : "COSMOS Error: Face Landmarker ไม่พร้อมใช้งาน";
            } else if (cosmosState === "inactive") {
                statusText.textContent = "COSMOS: ทำท่ามือค้าง 0.6 วินาทีเพื่อเปิด/ปิดพลัง";
            }
            animationFrameId = requestAnimationFrame(detectHands);
            return;
        }

        const fusionGestureHeld = isFusionGesture(leftHand, rightHand);
        fusionDebugStatus.textContent = [
            `RIGHT HAND: ${rightHand ? "FOUND" : "NOT FOUND"}`,
            `RIGHT OPEN PALM: ${isOpenPalmWithFingersTogether(rightHand) ? "YES" : "NO"}`,
            `LEFT FIST: ${isClosedFist(leftHand) ? "YES" : "NO"}`,
            `HAND CONTACT: ${fusionContactDetected ? "YES" : "NO"}`
        ].join("\n");
        updateFusion(frameNow, fusionGestureHeld);
        drawFusion(frameNow);

        visibleHands.forEach(landmarks => {
            ctx.strokeStyle = "#00ffcc";
            ctx.lineWidth = 3;

            connections.forEach(([a, b]) => {
                ctx.beginPath();
                ctx.moveTo(
                    landmarks[a].x * canvas.width,
                    landmarks[a].y * canvas.height
                );
                ctx.lineTo(
                    landmarks[b].x * canvas.width,
                    landmarks[b].y * canvas.height
                );
                ctx.stroke();
            });

            landmarks.forEach(point => {
                ctx.fillStyle = "#b8fff1";
                ctx.beginPath();
                ctx.arc(
                    point.x * canvas.width,
                    point.y * canvas.height,
                    2.5,
                    0,
                    Math.PI * 2
                );
                ctx.fill();
            });
        });

        const leftPointing = updateStableGesture(
            leftPointingState,
            leftHand ? isPointing(leftHand) : null
        );
        const rightPointing = updateStableGesture(
            rightPointingState,
            rightHand ? isPointing(rightHand) : null
        );
        const pinchState = updateStablePinch(rightHand);
        statusText.textContent =
            `Pinch ขวา: ${rightPinchState.active} | ชาร์จ: ${purpleCharged} | MURASAKI: ${powers.murasaki}`;
        const rightPinchPressed = pinchState.pressed;
        const rightPinchReleased = pinchState.released;

        const threeFingerGestureDetected =
            (leftHand && isThreeFingerGesture(leftHand)) ||
            (rightHand && isThreeFingerGesture(rightHand));
        if (threeFingerGestureDetected) {
            if (!sixEyesGestureLatched) {
                sixEyesGestureLatched = true;
                unlockSixEyes();
            }
        } else {
            sixEyesGestureLatched = false;
        }

        // ตรวจนิ้วชี้ชนกันเพื่อชาร์จ
        let touching = false;

        if (powers.murasaki && leftPointing && rightPointing) {
            const leftTip = leftHand[8];
            const rightTip = rightHand[8];

            const palmSize = (
                distance(leftHand[0], leftHand[9]) +
                distance(rightHand[0], rightHand[9])
            ) / 2;

            touching = distance(leftTip, rightTip) < palmSize * 0.22;
        }

        if (!touching) {
            murasakiTouchActive = false;
        }

        if (
            waitingForPinchRelease &&
            rightPinchReleased
        ) {
            waitingForPinchRelease = false;
            document.getElementById("powerStatus").textContent =
                "มีพลังที่เปิดใช้งาน";
        }

        if (
            akaWaitingForPinchRelease &&
            rightPinchReleased
        ) {
            akaWaitingForPinchRelease = false;
        }

        if (touching && !murasakiTouchActive) {
            murasakiTouchActive = true;

            if (
                !purpleCharged &&
                !projectile &&
                !waitingForPinchRelease &&
                hasEnoughMana(MURASAKI_MANA_COST)
            ) {
                purpleCharged = true;
                murasakiChargeStartedAt = performance.now();
                startMurasakiChargeSound(murasakiChargeStartedAt);

                document.getElementById("powerStatus").textContent =
                    "🟣 MURASAKI READY! บีบนิ้วชี้กับนิ้วโป้งขวาเพื่อยิง";
            }
        }

        // ยิงหนึ่งครั้งเมื่อบีบนิ้วชี้กับนิ้วโป้งขวา
        const firing =
            powers.murasaki &&
            purpleCharged &&
            rightPinchPressed &&
            !projectile &&
            !waitingForPinchRelease;

        let firedThisFrame = false;
        if (firing) {
            if (consumeMana(MURASAKI_MANA_COST)) {
                firePurple(
                    rightHand[8].x * canvas.width,
                    rightHand[8].y * canvas.height
                );

                if (powers.aka) {
                    akaWaitingForPinchRelease = true;
                }
                firedThisFrame = true;
            } else {
                waitingForPinchRelease = true;
                if (powers.aka) {
                    akaWaitingForPinchRelease = true;
                }
            }
        }

        const akaFiring =
            powers.aka &&
            rightPinchPressed &&
            !akaProjectile &&
            !akaWaitingForPinchRelease &&
            !firing;

        if (akaFiring) {
            if (consumeMana(AKA_PROJECTILE_MANA_COST)) {
                fireAKA(
                    rightHand[8].x * canvas.width,
                    rightHand[8].y * canvas.height
                );

                if (powers.murasaki) {
                    waitingForPinchRelease = true;
                }
            } else {
                akaWaitingForPinchRelease = true;
                if (powers.murasaki) {
                    waitingForPinchRelease = true;
                }
            }
        }

        if (powers.murasaki && purpleCharged && rightHand) {
            drawPower(
                rightHand[8].x * canvas.width,
                rightHand[8].y * canvas.height,
                "#c15aff",
                55,
                "murasaki"
            );
        }

        const aoEligible =
            powers.ao &&
            fusionState.phase === "idle" &&
            leftPointing &&
            !touching &&
            !purpleCharged &&
            !firedThisFrame;

        if (aoEligible) {
            if (!aoGestureActive) {
                aoGestureActive = true;
                aoActive = consumeMana(AO_MANA_COST);
                if (aoActive) playAOSound();
            }
        } else {
            aoGestureActive = false;
            aoActive = false;
        }

        // AO
        if (aoActive) {
            drawPower(
                leftHand[8].x * canvas.width,
                leftHand[8].y * canvas.height,
                "#168cff",
                28,
                "ao"
            );
        }

        const akaEligible =
            powers.aka &&
            fusionState.phase === "idle" &&
            rightPointing &&
            !touching &&
            !purpleCharged &&
            !firedThisFrame;

        if (akaEligible) {
            if (!akaGestureActive) {
                akaGestureActive = true;
                akaActive = consumeMana(AKA_MANA_COST);
                if (akaActive) {
                    akaEffectStartedAt = performance.now();
                    playAKASound();
                }
            }
        } else {
            akaGestureActive = false;
            akaActive = false;
        }

        // AKA
        if (akaActive) {
            drawPower(
                rightHand[8].x * canvas.width,
                rightHand[8].y * canvas.height,
                "#ff3030",
                28,
                "aka",
                akaEffectStartedAt
            );
        }

        drawPurpleProjectile();
        drawAKAProjectile();
        drawVoicePowerEffects(frameNow, Boolean(rightHand));

        if (sixEyesUnlocked) {
            drawSixEyesEffect();
        }
    }

    animationFrameId = requestAnimationFrame(detectHands);
}

function stopCamera() {
    if (!voiceMurasakiCharging) stopMurasakiChargeSound();
    stopPowerSounds();
    BuddhaMode.clear();
    CosmosMode.clear();
    cameraStartAttempt = null;
    running = false;
    if (animationFrameId !== null) {
        cancelAnimationFrame(animationFrameId);
        animationFrameId = null;
    }
    lastVideoTime = -1;
    previousPalmDistance = null;
    previousPalmSampleAt = 0;
    resetHandTrack(handTracks.left);
    resetHandTrack(handTracks.right);
    faceEyePositions = null;
    Object.assign(leftPointingState, { active: false, candidate: null, frames: 0 });
    Object.assign(rightPointingState, { active: false, candidate: null, frames: 0 });
    Object.assign(rightPinchState, {
        active: false,
        pinchFrames: 0,
        releaseFrames: 0
    });

    if (sixEyesAwakening) {
        leftAwakeningMovement.direction = 0;
        leftAwakeningMovement.halfCycles = 0;
        leftAwakeningMovement.extremeY = null;
        rightAwakeningMovement.direction = 0;
        rightAwakeningMovement.halfCycles = 0;
        rightAwakeningMovement.extremeY = null;
    }

    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }

    video.srcObject = null;
    video.style.visibility = "visible";
    if (!voiceMurasakiCharging) purpleCharged = false;
    if (!voiceMurasakiProjectile) {
        projectile = null;
        particles = [];
    }
    waitingForPinchRelease = false;
    murasakiTouchActive = false;
    aoGestureActive = false;
    aoActive = false;
    akaGestureActive = false;
    akaActive = false;
    akaProjectile = null;
    akaParticles = [];
    akaWaitingForPinchRelease = false;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    handCount.textContent = "ตรวจพบมือ: 0";
    statusText.textContent = "ปิดกล้องแล้ว";
    scheduleVoicePowerAnimation();
}

window.startCamera = startCamera;
window.stopCamera = stopCamera;
window.MagicVoiceBridge = Object.freeze({
    startHandControl: startCamera,
    stopHandControl: stopCamera,
    isHandControlOn: () => running,
    resumeAudio: activatePowerAudio,
    activatePower: activateVoicePower,
    startMurasakiCharge: startVoiceMurasakiCharge,
    releaseMurasakiCharge: releaseVoiceMurasakiCharge,
    fireMurasaki: fireVoiceMurasaki,
    toggleSixEyes: () => {
        toggleSixEyes();
        return {
            ok: true,
            message: `Six Eyes ${sixEyesUnlocked ? "ON" : "OFF"}.`
        };
    }
});
window.dispatchEvent(new Event("magicvoicebridge-ready"));
window.startCamera = startCamera;
window.stopCamera = stopCamera;
