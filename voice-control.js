const SpeechRecognitionConstructor =
    window.SpeechRecognition || window.webkitSpeechRecognition;
const panel = document.createElement("section");

Object.assign(panel.style, {
    position: "fixed",
    right: "16px",
    bottom: "16px",
    zIndex: "10000",
    width: "240px",
    padding: "14px",
    borderRadius: "12px",
    background: "rgba(15,20,30,0.94)",
    color: "white",
    fontFamily: "Arial, sans-serif",
    fontSize: "12px",
    textAlign: "left",
    boxShadow: "0 4px 18px rgba(0,0,0,0.35)"
});

panel.innerHTML = `
    <div style="font-weight:bold;margin-bottom:10px">CONTROL MODE</div>
    <button id="handControlToggle" type="button"
        style="width:100%;padding:9px;margin-bottom:7px;cursor:pointer">
        HAND CONTROL: OFF
    </button>
    <button id="voiceControlToggle" type="button"
        style="width:100%;padding:9px;margin-bottom:9px;cursor:pointer">
        VOICE CONTROL: OFF
    </button>
    <div>MICROPHONE: <span id="voiceMicStatus">OFF</span></div>
    <div style="margin-top:7px;line-height:1.4">
        LAST COMMAND: <span id="voiceLastCommand">—</span>
    </div>
`;
document.body.appendChild(panel);

const handControlButton = panel.querySelector("#handControlToggle");
const voiceControlButton = panel.querySelector("#voiceControlToggle");
const microphoneStatus = panel.querySelector("#voiceMicStatus");
const lastCommandDisplay = panel.querySelector("#voiceLastCommand");

let bridge = window.MagicVoiceBridge || null;
let recognition = null;
let voiceControlEnabled = false;
let recognitionStarting = false;
let recognitionListening = false;
let handControlStarting = false;
let lastRecognitionError = "";
let restartTimer = null;
let lastCommandName = "";
let lastCommandAt = 0;

function setHandControlButton() {
    if (!bridge) {
        handControlButton.textContent = "HAND CONTROL: UNAVAILABLE";
        handControlButton.disabled = true;
        return;
    }

    handControlButton.disabled = handControlStarting;
    handControlButton.textContent = handControlStarting
        ? "HAND CONTROL: STARTING..."
        : `HAND CONTROL: ${bridge.isHandControlOn() ? "ON" : "OFF"}`;
}

function setVoiceControlButton() {
    voiceControlButton.textContent =
        `VOICE CONTROL: ${voiceControlEnabled ? "ON" : "OFF"}`;
}

function setMicrophoneStatus(status) {
    microphoneStatus.textContent = status;
}

function parseVoiceCommand(transcript) {
    const normalized = transcript
        .toLowerCase()
        .replace(/[^a-z0-9\s]/g, " ")
        .replace(/\s+/g, " ")
        .trim();

    if (/(^|\s)(six eyes|sixeyes)(\s|$)/.test(normalized)) return "sixEyes";
    if (/(^|\s)release(\s|$)/.test(normalized)) return "release";
    if (/(^|\s)fire(\s|$)/.test(normalized)) return "fire";
    if (/(^|\s)(purple|murasaki)(\s|$)/.test(normalized)) return "purple";
    if (/(^|\s)blue(\s|$)/.test(normalized)) return "blue";
    if (/(^|\s)red(\s|$)/.test(normalized)) return "red";
    return null;
}

function executeVoiceCommand(command, transcript) {
    const now = Date.now();
    if (command === lastCommandName && now - lastCommandAt < 1400) {
        lastCommandDisplay.textContent =
            `${transcript} (duplicate ignored)`;
        return;
    }
    lastCommandName = command;
    lastCommandAt = now;

    if (!bridge) {
        lastCommandDisplay.textContent = "Power bridge unavailable.";
        return;
    }

    let result;
    try {
        switch (command) {
            case "blue":
                result = bridge.activatePower("ao");
                break;
            case "red":
                result = bridge.activatePower("aka");
                break;
            case "purple":
                result = bridge.startMurasakiCharge();
                break;
            case "sixEyes":
                result = bridge.toggleSixEyes();
                break;
            case "release":
                result = bridge.releaseMurasakiCharge();
                break;
            case "fire":
                result = bridge.fireMurasaki();
                break;
            default:
                return;
        }
    } catch (error) {
        lastCommandDisplay.textContent =
            `${transcript} → ERROR: ${error.message}`;
        console.error("Voice command failed.", error);
        return;
    }

    lastCommandDisplay.textContent =
        `${transcript} → ${result.message}`;
}

function handleRecognitionResults(event) {
    for (let index = event.resultIndex; index < event.results.length; index++) {
        const result = event.results[index];
        if (!result.isFinal) continue;

        const transcript = result[0].transcript.trim();
        const command = parseVoiceCommand(transcript);
        if (!command) {
            lastCommandDisplay.textContent =
                `${transcript} (no command recognized)`;
            continue;
        }
        executeVoiceCommand(command, transcript);
    }
}

function startRecognition() {
    if (
        !voiceControlEnabled ||
        !recognition ||
        recognitionListening ||
        recognitionStarting
    ) {
        return;
    }

    recognitionStarting = true;
    setMicrophoneStatus("STARTING");
    try {
        recognition.start();
    } catch (error) {
        recognitionStarting = false;
        if (error.name === "InvalidStateError") {
            clearTimeout(restartTimer);
            restartTimer = setTimeout(startRecognition, 300);
            return;
        }
        voiceControlEnabled = false;
        setVoiceControlButton();
        setMicrophoneStatus(`ERROR: ${error.message}`);
        console.error("Could not start voice recognition.", error);
    }
}

function createRecognition() {
    if (!SpeechRecognitionConstructor) return false;

    recognition = new SpeechRecognitionConstructor();
    recognition.lang = "en-US";
    recognition.continuous = true;
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;
    recognition.onstart = () => {
        recognitionStarting = false;
        recognitionListening = true;
        if (!voiceControlEnabled) {
            try {
                recognition.abort();
            } catch (error) {
                if (error.name !== "InvalidStateError") {
                    console.error("Could not stop voice recognition.", error);
                }
            }
            return;
        }
        lastRecognitionError = "";
        setMicrophoneStatus("LISTENING");
    };
    recognition.onresult = handleRecognitionResults;
    recognition.onerror = event => {
        lastRecognitionError = event.error;
        setMicrophoneStatus(`ERROR: ${event.error}`);
        if (
            event.error === "not-allowed" ||
            event.error === "service-not-allowed" ||
            event.error === "audio-capture"
        ) {
            voiceControlEnabled = false;
            setVoiceControlButton();
        }
    };
    recognition.onend = () => {
        recognitionStarting = false;
        recognitionListening = false;
        if (voiceControlEnabled) {
            setMicrophoneStatus("RECONNECTING");
            clearTimeout(restartTimer);
            restartTimer = setTimeout(startRecognition, 300);
        } else {
            setMicrophoneStatus(
                lastRecognitionError
                    ? `ERROR: ${lastRecognitionError}`
                    : "OFF"
            );
        }
    };
    return true;
}

function setVoiceControl(enabled) {
    if (!enabled) {
        voiceControlEnabled = false;
        clearTimeout(restartTimer);
        lastRecognitionError = "";
        if (recognition && (recognitionListening || recognitionStarting)) {
            try {
                recognition.abort();
            } catch (error) {
                if (error.name !== "InvalidStateError") {
                    console.error("Could not stop voice recognition.", error);
                }
            }
        }
        setVoiceControlButton();
        setMicrophoneStatus("OFF");
        return;
    }

    if (!SpeechRecognitionConstructor) {
        setMicrophoneStatus("NOT SUPPORTED");
        lastCommandDisplay.textContent =
            "Web Speech API is not available in this browser.";
        return;
    }

    try {
        if (!recognition && !createRecognition()) {
            setMicrophoneStatus("NOT SUPPORTED");
            return;
        }
        lastRecognitionError = "";
        if (bridge) bridge.resumeAudio();
        voiceControlEnabled = true;
        setVoiceControlButton();
        startRecognition();
    } catch (error) {
        voiceControlEnabled = false;
        setVoiceControlButton();
        setMicrophoneStatus(`ERROR: ${error.message}`);
        console.error("Could not enable voice control.", error);
    }
}

handControlButton.addEventListener("click", async () => {
    if (!bridge || handControlStarting) return;
    if (bridge.isHandControlOn()) {
        bridge.stopHandControl();
        setHandControlButton();
        return;
    }

    handControlStarting = true;
    setHandControlButton();
    try {
        await bridge.startHandControl();
    } catch (error) {
        lastCommandDisplay.textContent =
            `Could not start Hand Control: ${error.message}`;
        console.error("Could not start Hand Control.", error);
    } finally {
        handControlStarting = false;
        setHandControlButton();
    }
});

voiceControlButton.addEventListener("click", () => {
    setVoiceControl(!voiceControlEnabled);
});

const handStatus = document.getElementById("status");
if (handStatus) {
    new MutationObserver(setHandControlButton).observe(handStatus, {
        childList: true,
        characterData: true,
        subtree: true
    });
}

window.addEventListener("magicvoicebridge-ready", () => {
    bridge = window.MagicVoiceBridge || null;
    setHandControlButton();
});
setHandControlButton();
setVoiceControlButton();
