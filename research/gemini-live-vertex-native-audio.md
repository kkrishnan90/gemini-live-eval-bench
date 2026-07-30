# Building Conversational Voice Agents with the Gemini Live API on Vertex AI
### A complete technical guide to the GA model `gemini-live-2.5-flash-native-audio` and the `google-genai` Python SDK (`vertexai=True`)

---

## About this document

This is a practitioner's reference for building **real-time, spoken conversational agents** — voice bots that listen to a person, understand them, and talk back naturally — using the **Gemini Live API on Vertex AI** (part of Google Cloud's Gemini Enterprise Agent Platform). It focuses on one model, the generally available native-audio model **`gemini-live-2.5-flash-native-audio`**, and on the **`google-genai` Python SDK** as it behaves when you set `vertexai=True`.

Every statement about the SDK below was verified by reading the installed source of `google-genai` version 2.10.0 (the modules `live.py`, `_live_converters.py`, `types.py`, and `_api_client.py`). Every product-level statement comes from Google Cloud's own documentation on `cloud.google.com` / `docs.cloud.google.com`. The document deliberately avoids the consumer "AI Studio" / Gemini Developer API surface; where the two platforms differ, that difference is called out explicitly, because the SDK is shared between them and a handful of features behave differently or are rejected outright on Vertex.

A note on scope: this guide is about **conversational agents only**. It does not cover text-to-speech batch synthesis, music generation, or any non-conversational use of the SDK.

### Table of contents

1. [What the Live API is, and why "native audio" matters](#1)
2. [The model at a glance](#2)
3. [How a production deployment is structured](#3)
4. [Connecting: endpoints, regions, and authentication](#4)
5. [Setting up the SDK client for Vertex](#5)
6. [The session API: every method you will call](#6)
7. [Configuring a session with `LiveConnectConfig`](#7)
8. [Sending input to the model](#8)
9. [Reading the model's responses](#9)
10. [Voices, languages, and the native-audio features](#10)
11. [Turn-taking: voice activity detection and interruptions](#11)
12. [Giving the agent tools](#12)
13. [Keeping long conversations alive: limits, resumption, and compression](#13)
14. [Understanding token usage and billing](#14)
15. [How Vertex AI differs from the consumer API](#15)
16. [Best practices](#16)
17. [Reference tables](#17)
18. [Sources](#18)

---

<a name="1"></a>
## 1. What the Live API is, and why "native audio" matters

Most interactions with a large language model follow a request-and-response pattern: you send a complete prompt, you wait, and you receive a complete answer. That pattern is a poor fit for a spoken conversation, where both parties talk over a continuous stream of sound, take turns, pause, and interrupt one another.

The **Gemini Live API** is built for exactly this situation. Instead of a one-shot HTTP request, it opens a long-lived, two-way **WebSocket** connection (Google calls the underlying service `BidiGenerateContent`, for "bidirectional generate content"). Over that single connection, your application continuously streams microphone audio, camera frames, or text *up* to the model, while the model simultaneously streams its spoken audio and text *down* to you. The connection is **stateful**: the model remembers the conversation so far, manages whose turn it is to speak, and supports the user "barging in" to interrupt the model mid-sentence.

The model this guide covers, `gemini-live-2.5-flash-native-audio`, is a **native-audio** model, and that property is the heart of why it sounds good. A traditional voice assistant is built as a *pipeline* of three separate systems: a speech-to-text engine transcribes what the user said, a language model reads that transcript and writes a reply, and a text-to-speech engine reads the reply aloud. Each hand-off adds delay and discards information — the tone, emotion, and rhythm of the user's voice are thrown away the moment audio becomes text.

A native-audio model collapses that pipeline into one. A single model takes raw audio in and produces raw audio out, with no intermediate transcription step. This is what makes the responses both faster and dramatically more human-like, and it is what enables capabilities that a pipeline simply cannot offer — such as reacting to the *emotion* in a user's voice, switching languages mid-conversation without being told to, and choosing to stay silent when the user wasn't actually addressing it.

```mermaid
flowchart LR
    subgraph Legacy["Legacy pipeline (not this model)"]
      direction LR
      A1["Audio in"] --> S1["Speech to text"] --> L1["Language model"] --> S2["Speech synthesis"] --> A2["Audio out"]
    end
    subgraph NativeAudio["Native audio (this model)"]
      direction LR
      B1["Audio in"] --> M1["Single unified audio-native model"] --> B2["Audio out"]
    end
```

The diagram above contrasts the two architectures. The legacy pipeline on top loses information at every arrow; the native-audio model on the bottom preserves the full richness of the audio because it never leaves the audio domain.

---

<a name="2"></a>
## 2. The model at a glance

The following table summarises the concrete, documented characteristics of `gemini-live-2.5-flash-native-audio`. Each value is explained in depth in the relevant section later in the document.

| Property | Value |
|---|---|
| Model ID | `gemini-live-2.5-flash-native-audio` |
| Full resource path | `projects/PROJECT_ID/locations/LOCATION/publishers/google/models/gemini-live-2.5-flash-native-audio` |
| Launch stage | Generally Available (GA) |
| Maximum input tokens | 128,000 |
| Maximum output tokens | 64,000 |
| Context window | 128,000 tokens |
| Thinking | **Not supported** on this native-audio model (see note below) |
| Input audio format | Raw 16-bit PCM, 16 kHz, little-endian (`audio/pcm;rate=16000`) |
| Output audio format | Raw 16-bit PCM, 24 kHz, little-endian |
| Image and video input | `image/png`, `image/jpeg`; video supplied as still frames at 1 frame per second, ideally 768×768 |
| Voices | 30 high-definition voices |
| Languages | 24 languages |
| Response modality | Audio (this model does **not** support a text-only response; see below) |
| Concurrency | Up to 1,000 simultaneous sessions per project on pay-as-you-go |

Three of these rows deserve immediate clarification, because they surprise people.

A note on **thinking**. The `google-genai` SDK exposes a `thinking_config` field on `LiveConnectConfig`, and the Vertex serializer accepts it — but acceptance by the serializer is not the same as support by the model. The Vertex Live API surface is **native-audio only**, and the GA model `gemini-live-2.5-flash-native-audio` does **not** support thinking: the published "key features" for it are native audio, audio transcriptions, voice activity detection, affective dialog, proactive audio, and tool use — thinking is not among them, and Vertex has no Live API "thinking" documentation page. Setting `thinking_config` on a model that does not support thinking is an error, so leave it unset for this model. (Thinking is a capability of the half-cascade `gemini-live-2.5-flash` and of the base Gemini 2.5 Flash model; a separate `*-native-audio-thinking-dialog` variant existed only as a preview on the Gemini Developer API and is out of scope here.)

First, the **response modality is audio**. Native-audio models are designed to speak, and this model does not accept a configuration that asks it to return text only. If your application needs the words as text — for captions, logging, or analytics — you obtain them through *output transcription*, a feature that runs alongside the audio and gives you a running transcript of what the model is saying. Transcription is covered in section 10.

Second, the **input and output sample rates are different**: you send audio at 16 kHz and the model returns audio at 24 kHz. This asymmetry is intentional (16 kHz is sufficient to capture speech for recognition, while 24 kHz produces noticeably richer synthesised output), but it means your client code must be prepared to resample microphone input down to 16 kHz before sending, and to play back a 24 kHz stream. Both points reappear as best practices in section 16.

---

<a name="3"></a>
## 3. How a production deployment is structured

It is tempting to connect a browser or a mobile app directly to Vertex AI, but Google explicitly recommends against it. The recommended topology places **your own backend server in the middle**, between the user's device and Vertex AI.

```mermaid
flowchart LR
    subgraph Frontend["Frontend: browser or device"]
      MIC["Microphone, 16 kHz PCM"]
      CAM["Camera, JPEG at 1 FPS"]
      SPK["Speaker, 24 kHz PCM"]
    end
    subgraph Backend["Your secure backend"]
      PROXY["WebSocket to the client"]
      AUTH["ADC or OAuth2 bearer token"]
      LOGIC["Business logic, state, access control, tool execution"]
    end
    subgraph VertexAI["Vertex AI"]
      MODEL["gemini-live-2.5-flash-native-audio"]
    end
    MIC -->|"audio chunks"| PROXY
    CAM -->|"video frames"| PROXY
    PROXY --> LOGIC
    AUTH --> LOGIC
    LOGIC -->|"wss plus bearer token"| MODEL
    MODEL -->|"audio, text, tool calls"| LOGIC
    LOGIC --> SPK
```

There are three reasons for this design, and all three matter in practice.

The first is **security of credentials**. To call Vertex AI you need Google Cloud credentials — either an access token derived from a service account, or an API key. If the device talked to Vertex directly, those credentials would have to live on the device, where they could be extracted and abused. With a backend in the middle, the credentials never leave your server.

The second is **control**. Because every message passes through your server, you can run business logic before anything reaches the model: you can enforce per-user access rules, redact sensitive data, persist the conversation to your own database, rate-limit abusive callers, or execute tools on the user's behalf.

The third is **state management**. A Live session has time limits (described in section 13), and recovering gracefully from a dropped connection requires keeping a small amount of state — a session handle and a buffer of recently sent messages. A server is the natural place to hold that state.

In this architecture the device captures the microphone and camera and streams them to your backend over your own protocol (commonly a WebSocket of your own). Your backend authenticates to Vertex, maintains the upstream WebSocket to the model, relays audio and video up, relays the model's audio and tool calls down, and plays the result back to the device.

---

<a name="4"></a>
## 4. Connecting: endpoints, regions, and authentication

### The WebSocket endpoint

A Vertex Live session is established against a regional WebSocket endpoint of the form:

```
wss://LOCATION-aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent
```

The word **regional** is important: the `LOCATION` (for example `us-central1`) is part of the hostname, and your request is served from that region. For some models Google also offers a **global** endpoint (`aiplatform.googleapis.com`), which improves availability and reduces error rates but has its own separate quota and does not honour data-residency requirements. The two multi-regional locations `us` and `eu` are served from a slightly different host pattern, `aiplatform.LOCATION.rep.googleapis.com`.

There is one small version detail worth knowing. Google's hand-written WebSocket tutorial uses the API version `v1` in that path, whereas the `google-genai` SDK uses `v1beta1`. Both versions are valid; the SDK simply targets the beta version. You normally never type this URL yourself — the SDK constructs it for you — but it is useful to recognise when reading logs.

The very first thing the client sends after the WebSocket handshake is a **setup message** carrying the model name and the session configuration. The server processes it and replies with a `setupComplete` message that includes a `session_id`. Only after that exchange does audio begin to flow. Again, the SDK performs this handshake for you inside `connect()`.

### Authentication

There are two ways to authenticate to Vertex, and they are mutually exclusive.

The standard, production approach is **Application Default Credentials (ADC)**. You run `gcloud auth application-default login` (or attach a service account in a server environment), and the SDK obtains an OAuth 2.0 access token for you by calling Google's auth library with the `https://www.googleapis.com/auth/cloud-platform` scope, refreshing it as needed, and attaching it to the WebSocket as an `Authorization: Bearer <token>` header.

The alternative is **Vertex Express mode**, which uses a Vertex API key passed in the request headers instead of a bearer token. This is convenient for quick experiments. Note that project-and-location credentials and an API key cannot be combined — the SDK treats them as mutually exclusive, as it does an API key and explicit credentials.

The end-to-end handshake looks like this:

```mermaid
sequenceDiagram
    participant C as Client SDK
    participant V as Vertex LlmBidiService
    C->>V: WebSocket handshake with bearer token
    C->>V: setup message with model and config
    V-->>C: setupComplete with session_id
    loop conversation
        C->>V: realtime_input, client_content, or tool_response
        V-->>C: serverContent, toolCall, or usageMetadata
    end
    V-->>C: goAway about 60 seconds before disconnect
    C->>V: reconnect using the session handle
```

The final two steps — the `goAway` warning and the reconnection — are how a single logical conversation survives past the connection's time limit. That mechanism is the subject of section 13.

---

<a name="5"></a>
## 5. Setting up the SDK client for Vertex

The `google-genai` SDK can talk to either the Vertex platform or the consumer Gemini Developer API; you choose Vertex by passing `vertexai=True` (or by setting an environment variable). The Live API is only available through the **asynchronous** client, reached at `client.aio.live`.

```python
from google import genai

# Explicit configuration
client = genai.Client(vertexai=True, project="PROJECT_ID", location="us-central1")

# Equivalent configuration via environment variables:
#   GOOGLE_GENAI_USE_VERTEXAI=true   (the alias GOOGLE_GENAI_USE_ENTERPRISE wins on conflict)
#   GOOGLE_CLOUD_PROJECT=...
#   GOOGLE_CLOUD_LOCATION=...
```

Several behaviours are baked into the SDK's Vertex code path, and knowing them avoids confusion later. The SDK always targets the `v1beta1` API version on Vertex. If you provide neither a location nor an API key, the location quietly defaults to `global`, which resolves to the `aiplatform.googleapis.com` host. If you provide credentials but no project, the project is discovered from your Application Default Credentials. And the WebSocket URL is derived from the REST base URL simply by swapping the `https` scheme for `wss`.

The decision the SDK makes when choosing a host is summarised below.

```mermaid
flowchart TD
    Start["genai.Client(vertexai=True)"] --> Q{"How is the request authenticated and located?"}
    Q -->|"API key, Express mode"| Express["Host: aiplatform.googleapis.com"]
    Q -->|"location is global"| Global["Host: aiplatform.googleapis.com"]
    Q -->|"location is us or eu"| Multi["Host: aiplatform.LOCATION.rep.googleapis.com"]
    Q -->|"any other region"| Regional["Host: LOCATION-aiplatform.googleapis.com"]
    Express --> WS["Swap https for wss and append the LlmBidiService path"]
    Global --> WS
    Multi --> WS
    Regional --> WS
```

---

<a name="6"></a>
## 6. The session API: every method you will call

You open a session with `client.aio.live.connect(...)`, which is an asynchronous context manager. Entering the context performs the WebSocket handshake and the setup exchange; leaving it closes the connection. Inside the context you are handed an `AsyncSession` object, and almost all of your interaction with the model happens through its methods.

```python
config = {"response_modalities": ["AUDIO"]}
async with client.aio.live.connect(
    model="gemini-live-2.5-flash-native-audio", config=config
) as session:
    ...  # send and receive here
```

One constraint on `connect()` is worth noting up front: you cannot pass request-level HTTP options through the config. If you need to customise HTTP behaviour, set it on the client when you create it, not on the individual session.

The `AsyncSession` object exposes the following methods.

**`send_client_content(turns=..., turn_complete=True)`** sends turn-based content that is appended, *in order*, to the conversation history the server maintains. This is the method you use to prefill context before the conversation starts, or to conduct a text-style exchange. Because the ordering is guaranteed, the model cannot respond quite as quickly as it can to realtime input, so this method is not the right choice for streaming live microphone audio. Setting `turn_complete=False` lets you send several pieces of content that accumulate before the model is asked to respond; the default, `True`, asks the model to reply immediately. Sending client content interrupts any generation already in progress.

**`send_realtime_input(...)`** is the workhorse for live conversation. It sends a single piece of realtime input and is optimised for low latency rather than strict ordering. You pass exactly one keyword argument per call — the method raises an error if you pass more than one. The accepted arguments are `audio` (a chunk of microphone PCM), `video` (a camera frame), `text`, `media` (a generic media blob), `audio_stream_end` (a flag telling the model the microphone was switched off), and `activity_start` / `activity_end` (manual turn markers). The model decides when the user has finished speaking using voice activity detection, so you generally just keep streaming `audio` chunks and let the model handle turn-taking. Two of the arguments are mode-specific: `audio_stream_end` is only meaningful when automatic voice detection is enabled, and `activity_start` / `activity_end` are only meaningful when it is disabled (see section 11).

**`send_tool_response(function_responses=...)`** returns the results of tool calls the model requested. When the model wants to call one of your functions, it sends you a tool-call message; you execute the function and reply with this method. On Vertex, the function response does **not** need to carry the `id` of the original call (on the consumer API it does — one of the platform differences in section 15).

**`receive()`** is an asynchronous iterator that yields the model's response messages. It is important to understand its exact behaviour: `receive()` yields the messages for **one model turn**, and it stops after yielding the message that marks the turn complete. In other words, a single `async for message in session.receive()` loop drains exactly one turn and then ends. To carry on a continuous conversation, you wrap that loop in an outer loop and call `receive()` again for the next turn.

**`close()`** closes the underlying WebSocket. When you use the `async with` form, this happens automatically on exit.

Two further methods exist but are **deprecated** and should not be used in new code: `send(...)`, a generic sender superseded by the three specific senders above, and `start_stream(...)`, superseded by combining `receive()` with `send_realtime_input(...)`.

The flow of these methods is shown below.

```mermaid
flowchart LR
    subgraph Sending["Sending to the model"]
      SCC["send_client_content<br/>ordered, turn-based"]
      SRI["send_realtime_input<br/>realtime, one argument per call"]
      STR["send_tool_response<br/>function results"]
    end
    WS(["WebSocket session"])
    RCV["receive<br/>yields one turn of messages"]
    SCC --> WS
    SRI --> WS
    STR --> WS
    WS --> RCV
```

### Choosing between `send_client_content` and `send_realtime_input`

These two methods are easy to confuse, so the table below contrasts them directly. The short version: use `send_realtime_input` for live microphone and camera data, and use `send_client_content` for everything that needs to be placed in the history in a precise order, such as priming the conversation before it begins.

| Aspect | `send_client_content` | `send_realtime_input` |
|---|---|---|
| Ordering | Guaranteed and in order | Best-effort, optimised for latency |
| How a turn ends | Explicitly, via `turn_complete` | Inferred from user activity (voice detection) |
| Added to conversation history? | Yes | No — always treated as live user input |
| Best used for | Prefilling context, text turns, non-realtime exchanges | Streaming microphone audio and camera frames |

Google advises against interleaving the two methods within a single conversation, because mixing ordered and latency-first input can produce unexpected results.

A complete minimal conversational loop looks like this. Note the outer `while True`, which is required because each `receive()` call covers only one turn:

```python
from google.genai import types

config = {"response_modalities": ["AUDIO"]}
async with client.aio.live.connect(
    model="gemini-live-2.5-flash-native-audio", config=config
) as session:
    await session.send_realtime_input(
        audio=types.Blob(data=pcm16_16khz, mime_type="audio/pcm;rate=16000")
    )
    while True:                       # each iteration handles one model turn
        async for message in session.receive():
            if message.data:          # 24 kHz PCM audio from the model
                play(message.data)
            if (message.server_content
                    and message.server_content.output_transcription):
                print(message.server_content.output_transcription.text)
        # the turn is complete here; loop back to receive the next turn
```

---

<a name="7"></a>
## 7. Configuring a session with `LiveConnectConfig`

Everything about how a session behaves is decided by the configuration object you pass to `connect()`. In the SDK this is `LiveConnectConfig`; you may pass it as a typed object or as a plain dictionary. On the wire, every field is nested under a `setup` object.

The table below lists every field, what it does, and whether it is valid on Vertex. The "Valid on Vertex" column reflects what the SDK's Vertex serializer actually accepts — a field marked as rejected will raise an error if you try to use it on Vertex.

| Field | What it controls | Valid on Vertex |
|---|---|---|
| `response_modalities` | The output type the model returns. On Vertex this defaults to audio if you leave it unset. For this native-audio model it must be audio. | Yes |
| `system_instruction` | The agent's persona, rules, and guardrails. Text only. | Yes |
| `speech_config` | Which voice the model speaks with, and the language code. | Yes |
| `temperature`, `top_p`, `top_k` | Sampling controls that govern how random or focused the model's word choices are. Lower values give safer, more predictable replies; higher values give more varied ones. | Yes |
| `max_output_tokens` | An upper bound on how many tokens a single response may contain. | Yes |
| `seed` | A fixed number that makes the model attempt to reproduce the same output for the same input. | Yes |
| `media_resolution` | The resolution at which incoming images and video are processed; lower resolution costs fewer tokens and less latency. | Yes |
| `thinking_config` | Controls the model's internal "thinking". The Vertex serializer accepts the field, but the GA native-audio model does **not** support thinking — setting it on a model that does not support thinking is an error, so leave it unset here. | Field accepted; **not supported by this model** |
| `enable_affective_dialog` | When true, the model perceives the emotion in the user's voice and adapts its replies. A native-audio feature. | Yes |
| `proactivity` | Enables Proactive Audio, where the model decides for itself whether a given utterance deserves a response. A native-audio feature. | Yes |
| `tools` | The functions and built-in tools the agent may use. Must be declared once, at session start. | Yes |
| `session_resumption` | Enables the resumption mechanism so a dropped connection can be recovered. | Yes |
| `context_window_compression` | Enables automatic pruning of old conversation history so long sessions do not overflow the context window. | Yes |
| `realtime_input_config` | Controls voice activity detection, interruption behaviour, and what counts as part of a turn. | Yes |
| `input_audio_transcription` | Produces a transcript of what the user said. | Yes |
| `output_audio_transcription` | Produces a transcript of what the model said — your source of text when output is audio. | Yes |
| `explicit_vad_signal` | Makes the server emit explicit start-of-speech and end-of-speech events. | **Vertex only** (rejected on the consumer API) |
| `history_config` | Controls how an initial history is exchanged before the live conversation begins. | Yes |
| `avatar_config` | Configures an animated avatar that produces video alongside the audio. | Yes |
| `safety_settings` | Content-safety thresholds. On Vertex you may additionally choose the scoring `method`. | Yes |
| `generation_config` | A legacy nested object for the sampling fields above. Deprecated — set the fields directly on `LiveConnectConfig` instead. | Yes |
| `translation_config` | Configures streaming translation. | **Rejected on Vertex** (consumer API only) |

A few fields have behaviour subtle enough to call out beyond the table.

`history_config` carries a single boolean, `initial_history_in_client_content`. When it is true, the server — immediately after `setupComplete` — first consumes the `client_content` messages you send as *initial history*, without calling the model, until you mark a turn complete. This lets you seed a brand-new connection with prior conversation before the live exchange begins, which is the foundation of the reconnection strategy in section 13.

`avatar_config` is how you request a talking-head video avatar in addition to spoken audio. You either name a prebuilt avatar (`avatar_name`) or supply your own reference image through `customized_avatar` (which expects a portrait image in a 9:16 aspect ratio, at least 704×1280 pixels). You can also set the audio and video bitrates.

`safety_settings` on Vertex accepts a scoring `method` in addition to the usual category and threshold — a field that does not exist on the consumer API.

---

<a name="8"></a>
## 8. Sending input to the model

At the protocol level, everything the client sends is one of four message types: the `setup` message (which the SDK sends for you — you never construct it yourself), `client_content`, `realtime_input`, and `tool_response`. The three you actually use map directly onto the three send methods from section 6.

```mermaid
flowchart TD
    LCM["A client message is one of:"] --> S["setup, sent by the SDK only"]
    LCM --> CC["client_content: turns plus turn_complete"]
    LCM --> RI["realtime_input: audio, video, text, or activity markers"]
    LCM --> TR["tool_response: function results"]
```

**Client content** (`client_content`) carries a list of conversation turns and a `turn_complete` flag. Everything in it is unconditionally appended to the conversation history and used to prompt the model. Sending it interrupts any generation already underway, which makes it a clean way to "take the floor".

**Realtime input** (`realtime_input`) is different in character. It can be sent continuously without interrupting the model, it has no explicit end-of-turn (the model infers the end of a turn from the user's activity), it is processed incrementally so the model can begin responding before the user has finished, and it is always interpreted as the user's live input — it never becomes part of the stored history in the way client content does. Within realtime input, the `audio_stream_end` flag tells the model the microphone has been switched off (only valid when automatic voice detection is enabled; the stream can be reopened simply by sending audio again), and the `activity_start` / `activity_end` markers manually delimit a turn (only valid when automatic voice detection is disabled).

**Tool response** (`tool_response`) carries the results of function calls, matched to the model's requests. It is covered in section 12.

---

<a name="9"></a>
## 9. Reading the model's responses

Each message you receive from `receive()` is a `LiveServerMessage`. At the top level, exactly one of its fields is normally populated, and the field tells you what kind of event this is. The table below describes them.

| Message field | What it means |
|---|---|
| `setup_complete` | The handshake finished; carries the `session_id`. |
| `server_content` | The model's generated output — the bulk of a conversation. Detailed below. |
| `tool_call` | The model is asking you to run one or more functions; each call has an `id`. |
| `tool_call_cancellation` | Previously requested calls should be cancelled (this happens when the user interrupts). Undo any side effects if necessary. |
| `usage_metadata` | Token accounting for billing and monitoring (section 14). |
| `go_away` | The server is about to disconnect; `time_left` tells you how long you have. Your cue to reconnect. |
| `session_resumption_update` | A new resumption handle and related bookkeeping (section 13). |
| `voice_activity_detection_signal` | An explicit voice-activity signal (only when you have opted in, and the feature is allowlisted). |
| `voice_activity` | A voice-activity event with its type and an audio offset. |

For convenience, `LiveServerMessage` also offers two shortcut properties. The `.text` property concatenates all the text parts of the message, and the `.data` property concatenates all the inline audio bytes — so in a typical audio loop you read `.data` to get sound to play. Both log a warning if the message also contains parts of the other kind.

The richest field is `server_content`, which carries the actual generated turn and a number of signals about its progress.

| Field within `server_content` | What it means |
|---|---|
| `model_turn` | The generated content itself: audio (as inline data), text, and so on. |
| `turn_complete` | The model has finished this turn and will not speak again until you send more input. |
| `generation_complete` | The model has finished *generating*; because audio still has to play out, this can arrive shortly before `turn_complete`. |
| `interrupted` | The user interrupted. This is your signal to stop playback immediately and discard any audio still queued. |
| `input_transcription` | A transcript of what the user said. |
| `output_transcription` | A transcript of what the model said — this is how you get text while the output modality is audio. |
| `interim_input_transcription` | A low-latency, partial transcript that updates while the user is still speaking. |
| `grounding_metadata` | Citations and sources when grounding (Search or RAG) is in use. |
| `url_context_metadata` | Metadata from the URL-context tool. |
| `turn_complete_reason` | Why the turn ended — for example a malformed function call, a rejected response, or a safety block. |
| `waiting_for_input` | The model has paused because it expects the user to continue speaking. |

The lifecycle of a turn ties these signals together:

```mermaid
stateDiagram-v2
    [*] --> SetupComplete
    SetupComplete --> Listening
    Listening --> Generating: user turn ends
    Generating --> Interrupted: user barges in
    Interrupted --> Listening
    Generating --> GenerationComplete: model finishes generating
    GenerationComplete --> TurnComplete: after audio plays out
    TurnComplete --> Listening
    Generating --> ToolCall: model requests a tool
    ToolCall --> Generating: tool response sent
    Listening --> GoAway: about 60 seconds before disconnect
    GoAway --> [*]
```

---

<a name="10"></a>
## 10. Voices, languages, and the native-audio features

### Choosing a voice and language

You select the model's voice through `speech_config`. In code:

```python
from google.genai.types import (
    LiveConnectConfig, SpeechConfig, VoiceConfig, PrebuiltVoiceConfig,
)

config = LiveConnectConfig(
    response_modalities=["AUDIO"],
    speech_config=SpeechConfig(
        voice_config=VoiceConfig(
            prebuilt_voice_config=PrebuiltVoiceConfig(voice_name="Kore"),
        ),
        language_code="en-US",
    ),
)
```

The native-audio model produces output in a **single prebuilt voice**, which you choose by name. It also switches languages naturally during a conversation without being told to in advance — a consequence of being a native-audio model. You can still set a `language_code` for consistency, and you can restrict which languages it will speak by saying so in the system instructions. When you need the model to respond in a specific non-English language, Google recommends reinforcing it in the system instructions with a phrase such as: `RESPOND IN <LANGUAGE>. YOU MUST RESPOND UNMISTAKABLY IN <LANGUAGE>.`

The model offers **30 high-definition voices**, each with its own character. The full list, with the timbre Google ascribes to each, is below.

| Voice | Character | Voice | Character | Voice | Character |
|---|---|---|---|---|---|
| Zephyr | Bright | Puck | Upbeat | Charon | Informative |
| Kore | Firm | Fenrir | Excitable | Leda | Youthful |
| Orus | Firm | Aoede | Breezy | Callirrhoe | Easy-going |
| Autonoe | Bright | Enceladus | Breathy | Iapetus | Clear |
| Umbriel | Easy-going | Algieba | Smooth | Despina | Smooth |
| Erinome | Clear | Algenib | Gravelly | Rasalgethi | Informative |
| Laomedeia | Upbeat | Achernar | Soft | Alnilam | Firm |
| Schedar | Even | Gacrux | Mature | Pulcherrima | Forward |
| Achird | Friendly | Zubenelgenubi | Casual | Vindemiatrix | Gentle |
| Sadachbia | Lively | Sadaltager | Knowledgeable | Sulafat | Warm |

The 24 supported languages, with their BCP-47 codes, are: Arabic – Egyptian (`ar-EG`), Bengali – Bangladesh (`bn-BD`), Dutch – Netherlands (`nl-NL`), English – India (`en-IN`, bundled with `hi-IN`), English – United States (`en-US`), French – France (`fr-FR`), German – Germany (`de-DE`), Hindi – India (`hi-IN`), Indonesian – Indonesia (`id-ID`), Italian – Italy (`it-IT`), Japanese – Japan (`ja-JP`), Korean – Korea (`ko-KR`), Marathi – India (`mr-IN`), Polish – Poland (`pl-PL`), Portuguese – Brazil (`pt-BR`), Romanian – Romania (`ro-RO`), Russian – Russia (`ru-RU`), Spanish – United States (`es-US`), Tamil – India (`ta-IN`), Telugu – India (`te-IN`), Thai – Thailand (`th-TH`), Turkish – Turkey (`tr-TR`), Ukrainian – Ukraine (`uk-UA`), and Vietnamese – Vietnam (`vi-VN`).

### Affective Dialog

Affective Dialog is the feature that lets the model perceive *how* the user is speaking — their tone and emotional state — and respond appropriately, rather than reacting only to the literal words. You enable it with a single flag:

```python
config = LiveConnectConfig(response_modalities=["AUDIO"], enable_affective_dialog=True)
```

Google notes a caveat: because Affective Dialog changes how the model interprets input, it can occasionally produce unexpected results, so it is worth testing against your own conversations.

### Proactive Audio

By default the model treats every utterance it hears as something to respond to. Proactive Audio changes that. When enabled, the model decides for itself whether a given piece of speech was actually directed at it, and stays silent when it concludes the speech was not — for example, background chatter or the user talking to someone else in the room.

```python
from google.genai.types import ProactivityConfig

config = LiveConnectConfig(
    response_modalities=["AUDIO"],
    proactivity=ProactivityConfig(proactive_audio=True),
)
```

There is a billing nuance to Proactive Audio: while the model is listening, the incoming audio is charged as input tokens, but output audio tokens are only charged when the model actually chooses to respond.

Of these native-audio capabilities, Proactive Audio is still a **Preview** feature, while Affective Dialog and the 30 prebuilt voices are part of the GA feature set.

---

<a name="11"></a>
## 11. Turn-taking: voice activity detection and interruptions

A natural conversation depends on knowing when each party starts and stops speaking, and on letting the user interrupt. The mechanism behind this is **Voice Activity Detection (VAD)**. When VAD detects that the user has started speaking while the model is talking, the model's current response is cancelled and discarded — only the portion already delivered to the client is retained in the history — and the server sends a message reporting the interruption, discarding any pending tool calls and returning their IDs so you can undo side effects.

There are three ways to manage turn-taking, in increasing order of control.

**The default is automatic, server-side VAD.** You do nothing special; the model detects turns for you. You can, however, tune it through `realtime_input_config.automatic_activity_detection`:

```python
config = {
    "response_modalities": ["AUDIO"],
    "realtime_input_config": {
        "automatic_activity_detection": {
            "disabled": False,                    # the default
            "start_of_speech_sensitivity": "low",
            "end_of_speech_sensitivity": "low",
            "prefix_padding_ms": 20,
            "silence_duration_ms": 100,
        }
    },
}
```

The two sensitivity settings determine how eagerly the model decides that speech has started or ended. The `prefix_padding_ms` value is how much speech must be heard before the model commits to "the user has started talking" — lower values make detection more responsive but increase false triggers. The `silence_duration_ms` value is how much silence must pass before the model decides the user has stopped — higher values tolerate natural pauses but add latency before the model replies. One platform-specific detail: on Vertex the start and end sensitivities default to *low*, whereas on the consumer API they default to *high*.

**The second option keeps automatic VAD but asks for explicit signals.** By setting `explicit_vad_signal=True`, you still let the model detect turns, but you also receive start-of-speech and end-of-speech events you can monitor:

```python
config = LiveConnectConfig(explicit_vad_signal=True)
# then, in the receive loop, inspect message.voice_activity
```

This field is Vertex-only; it is rejected on the consumer API.

**The third option turns automatic VAD off entirely and puts you in charge.** You disable detection and then bracket each user turn yourself with explicit activity markers:

```python
from google.genai import types

config = LiveConnectConfig(
    realtime_input_config=types.RealtimeInputConfig(
        automatic_activity_detection=types.AutomaticActivityDetection(disabled=True),
    ),
)
# around each user turn:
await session.send_realtime_input(activity_start=types.ActivityStart())
await session.send_realtime_input(
    audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000")
)
await session.send_realtime_input(activity_end=types.ActivityEnd())
```

Two related settings on `realtime_input_config` shape turn behaviour further. `activity_handling` decides whether the start of user activity interrupts the model (the default, often called "barge-in") or leaves it uninterrupted. `turn_coverage` decides whether a user's turn includes only their active speech (the default) or all input since the last turn, including silence.

```mermaid
flowchart TD
    A{"Is automatic detection disabled?"} -->|"No, the default"| B["Server-side Gemini VAD detects turns"]
    A -->|"Yes"| F["You send ActivityStart and ActivityEnd yourself"]
    B --> C{"Is explicit_vad_signal set?"}
    C -->|"Yes"| D["You also receive start and end of speech events"]
    C -->|"No"| E["Silent automatic turn-taking"]
```

---

<a name="12"></a>
## 12. Giving the agent tools

A conversational agent becomes far more useful when it can *do* things — look up an order, check the weather, search the web. The Live API supports this through tools, with one firm rule: **all tools must be declared when the session is created**, in `LiveConnectConfig.tools`. You cannot add a tool partway through a conversation.

The tools the Vertex Live API accepts are: your own function declarations; Google Search grounding; Google Search retrieval; code execution; Vertex AI RAG retrieval (for grounding on your own document corpus — this is a Vertex-only tool); enterprise web search; Google Maps; URL context; Parallel AI search; computer use; and MCP servers. (One tool, file search, exists in the SDK but is rejected on Vertex; it belongs to the consumer API.)

### Function calling

Function calling is the mechanism by which the model asks your application to run code. You declare the functions at setup; during the conversation the model emits a tool call; you execute the function and return the result.

```python
from google.genai import types

tools = [{
    "function_declarations": [{
        "name": "get_weather",
        "description": "Get the weather for a city. Call only after the user names a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }]
}]
config = {"response_modalities": ["AUDIO"], "tools": tools}

async with client.aio.live.connect(
    model="gemini-live-2.5-flash-native-audio", config=config
) as session:
    await session.send_realtime_input(audio=...)
    while True:
        async for message in session.receive():
            if message.tool_call:
                for call in message.tool_call.function_calls:
                    result = run_my_function(call.name, call.args)
                    await session.send_tool_response(
                        function_responses=types.FunctionResponse(
                            name=call.name,
                            response={"result": result},
                            id=call.id,          # optional on Vertex
                        )
                    )
```

Two details matter here. First, as noted earlier, the `id` on a function response is optional on Vertex (it is required on the consumer API). Second, function calls can be scheduled in a **non-blocking** way: a function response can be marked so that its result is added to the conversation silently, added when the model is next idle (the default), or used to interrupt the model immediately. This lets a slow tool run without freezing the conversation.

### Grounding

Some tools are handled entirely by the server, with no round-trip to your code. **Google Search grounding** is enabled simply by including it in the tools list (`tools=[{"google_search": {}}]`); the model may even generate and run small pieces of code to perform the search, in which case the response includes both the executable code and its result. **Vertex AI RAG** grounding connects the agent to your own document corpus: you reference a RAG resource, and the server automatically retrieves relevant passages — unlike function calling, you do not execute anything. A single request may combine up to ten grounding sources.

```mermaid
flowchart LR
    U["User audio or text"] --> M{"Model"}
    M -->|"function declarations"| TC["tool_call, you execute, then send_tool_response"]
    M -->|"Google Search or RAG"| G["Server-side retrieval"]
    G --> M
    TC --> M
    M --> R["Audio response with grounding metadata"]
```

---

<a name="13"></a>
## 13. Keeping long conversations alive: limits, resumption, and compression

Live sessions are bounded by several limits, and a robust agent must plan around all of them. The table collects the documented figures.

| Limit | Value |
|---|---|
| WebSocket connection lifetime | About 10 minutes |
| Default session length | 10 minutes, with a `goAway` warning 60 seconds before the end |
| Audio-only session without compression | About 15 minutes |
| Audio-plus-video session without compression | About 2 minutes |
| Context window | 128,000 tokens |
| Token accumulation rate | About 25 tokens per second of audio; about 258 tokens per second of video |
| Concurrent sessions | 1,000 per project on pay-as-you-go (not applicable to Provisioned Throughput) |
| Resumption data retention | Up to 24 hours |
| Session extension | In 10-minute increments, unlimited times, available only through the SDK |

These limits arise from two separate causes, and it helps to keep them apart. The **connection** lasts about ten minutes because of WebSocket constraints; when the connection ends, the session ends with it — unless you reconnect using a resumption handle. Separately, the **context window** fills up as audio and video tokens accumulate; an audio-only conversation hits this wall at roughly fifteen minutes, and an audio-and-video conversation much sooner, unless you enable compression. The two problems have two different solutions: session resumption for the connection limit, and context-window compression for the token limit.

One more practical note: the model and most setup parameters are fixed once the setup message is processed. System instructions can be adjusted mid-session, but you cannot change the model.

### Surviving dropped connections with session resumption

Session resumption lets a single logical conversation outlive the connection it started on — whether the connection ended because of the ten-minute limit, a `goAway`, or a network blip such as a phone switching from Wi-Fi to cellular. You enable it like this:

```python
from google.genai import types

session_handle = None  # populated as the session runs
live_config = types.LiveConnectConfig(
    session_resumption=types.SessionResumptionConfig(
        handle=session_handle,
        transparent=True,
    ),
)
```

The recommended pattern is *transparent* resumption (`transparent=True`, a Vertex-only field). With it enabled, the server periodically sends a `session_resumption_update` message containing a fresh handle, a `resumable` flag, and the index of the last client message it has processed. Your job is to:

- store the latest handle whenever `resumable` is true;
- keep a buffer of the messages you have sent, removing those the server has acknowledged (using the last-processed index);
- maintain a message index that starts at 1 (an index of 0 signals that the session is not resumable), increments with every message, and resets to 1 on each new connection;
- on a `goAway`, or on a network error (the SDK surfaces these as `APIError`, commonly with WebSocket close codes 1000 or 1006), reconnect using the latest handle and replay any buffered messages the server had not yet acknowledged.

```mermaid
sequenceDiagram
    participant App
    participant V as Vertex
    App->>V: connect with transparent resumption
    V-->>App: session_resumption_update with handle and resumable
    App->>App: store handle, prune buffer up to last processed index
    V-->>App: goAway with time_left
    App->>V: reconnect with the latest handle, index reset to 1
    App->>V: replay unacknowledged buffered messages
```

There is an important data-governance caveat. Resumption works by caching the session state — including audio, video, and text — for up to 24 hours. If your application has a zero-data-retention requirement, you must **not** enable session resumption.

### Surviving the context limit with compression

The other limit is the context window. Because audio accumulates at roughly 25 tokens per second, an unmanaged session fills 128,000 tokens surprisingly quickly, after which the model may slow down, hallucinate, or be terminated. Context-window compression solves this by having the server automatically discard the oldest turns once a threshold is crossed:

```python
from google.genai import types

live_config = types.LiveConnectConfig(
    context_window_compression=types.ContextWindowCompressionConfig(
        trigger_tokens=100_000,
        sliding_window=types.SlidingWindow(target_tokens=4_000),
    ),
)
```

When the accumulated tokens exceed `trigger_tokens`, the server slides a window over the history, trimming the oldest turns down toward `target_tokens` (if you leave the target unset, it defaults to half the trigger). System instructions and any prefix turns are always preserved, and the cut is made at a clean turn boundary. The benefit is that a conversation can run effectively forever; the cost is that the model genuinely forgets the trimmed history, which can affect the quality of long conversations. (In Vertex AI Studio, the same controls appear as sliders, with the maximum context settable between 5,000 and 128,000 tokens and the target between 0 and 128,000.)

---

<a name="14"></a>
## 14. Understanding token usage and billing

Every server message can carry a `usage_metadata` object, and reading it is how you track cost and monitor a session in real time:

```python
async for response in session.receive():
    if response.usage_metadata is not None:
        print("Token usage:", response.usage_metadata)
```

The key thing to understand about billing is that **each turn is charged for the entire context**, not merely the new input — the running conversation history and the system instruction are billed on every turn, which is another reason context-window compression matters for cost as well as for quality.

The `usage_metadata` object breaks the count down in detail: tokens in the prompt, tokens served from cached content, tokens in the response, tokens consumed by tool-use prompts, tokens spent on the model's internal thinking, and the total — each also available as a per-modality breakdown. On Vertex it additionally reports a `traffic_type`, which distinguishes pay-as-you-go traffic from priority and flex traffic (and reflects Provisioned Throughput). One field, `service_tier`, is *not* supported on Vertex; it exists only on the consumer API.

---

<a name="15"></a>
## 15. How Vertex AI differs from the consumer API

The `google-genai` SDK is a single library that can target either Vertex AI or the consumer Gemini Developer API, and the `vertexai=True` flag is what switches between them. Internally the SDK routes every Live message through one of two sets of converters, and those converters enforce real differences: a field that belongs to the other platform is not silently ignored, it raises an error. Because this guide is Vertex-only, the table below exists so you can recognise and avoid the consumer-only features, and take advantage of the Vertex-only ones.

```mermaid
flowchart TB
    SDK["google-genai, a single SDK"] --> F{"Is vertexai set to True?"}
    F -->|"Yes"| VTX["Vertex converters<br/>LlmBidiService, ADC auth, v1beta1"]
    F -->|"No"| MLD["Consumer converters<br/>GenerativeService, API key"]
    VTX --> X1["Rejects translation_config, file_search,<br/>and enable_enhanced_civic_answers"]
    MLD --> X2["Rejects explicit_vad_signal, transparent resumption,<br/>SafetySetting.method, and Vertex RAG retrieval"]
```

| Behaviour or field | On Vertex AI | On the consumer API |
|---|---|---|
| WebSocket service | `google.cloud.aiplatform` `LlmBidiService` | `google.ai.generativelanguage` `GenerativeService` |
| Authentication | ADC bearer token, or a Vertex Express API key | API key |
| API version used by the SDK | `v1beta1` | `v1beta` |
| Default response modality | Defaults to audio if unset | Not defaulted |
| `id` on a function response | Optional | Required |
| `explicit_vad_signal` | Supported | Rejected |
| Transparent session resumption | Supported | Rejected |
| `SafetySetting.method` | Supported | Rejected |
| Vertex AI RAG retrieval tool | Supported | Rejected |
| `file_search` tool | Rejected | Supported |
| `translation_config` | Rejected | Supported |
| `enable_enhanced_civic_answers` | Rejected | Supported |
| `usage_metadata.traffic_type` | Reported | Not reported |
| `usage_metadata.service_tier` | Not supported | Reported |

---

<a name="16"></a>
## 16. Best practices

These recommendations come directly from Google Cloud's best-practices, session-management, and capability documentation for the Live API. They are organised by theme.

### Designing system instructions

Google recommends structuring an agent's system instructions in a specific order: **persona first, then conversational rules, then guardrails**. If you are building several agents, give each its own distinct set of instructions rather than combining them.

The **persona** should describe the agent's name, role, and characteristics. If you want a particular accent, state the output language as well — for instance, a British accent paired with English.

The **conversational rules** should be written in the order you expect the model to follow them, and you should distinguish between one-time steps and repeating loops. A one-time step might be gathering the caller's name and account number at the start; a loop might be letting the caller move freely between topics such as pricing, returns, and delivery for as long as they wish. When a step involves calling a tool, describe that call in its own clear sentence — for example, "First, ask the user for their name and account number. Then call `get_user_info` with those details."

The **guardrails** should state plainly what the model must not do, ideally with concrete "if this happens, do that" examples. If the model still is not precise enough, Google suggests using the word "unmistakably" to push it toward precision.

### Defining tools precisely

For every function you expose, provide a clear name, a description, its parameters, and — critically — the conditions under which it should be invoked. Telling the model *when* to call a tool is as important as telling it what the tool does. Remember that all tools must be declared at the start of the session.

### Writing effective prompts

Keep prompts clear and focused, and include examples of both what the model should do and what it should not. Limit yourself to one prompt per persona or role at a time. Rather than one enormous multi-page prompt, prefer **prompt chaining** — the model performs best when each step asks for a single function call. A practical chaining pattern is to instruct the model to call a `get_next_prompt` function after finishing each task, and to feed it the next instruction from a list. Finally, remember that the model waits for the user to speak first; if you want the agent to open the conversation with a greeting, you must prompt it to do so, and you can include details about the user to personalise that greeting.

### Controlling language and voice

Set the language and voice explicitly to keep them consistent; without an explicit setting, the model may drift to a different language depending on the conversation. You can restrict the languages the agent will speak through the system instructions, and for non-English output you can reinforce the requirement with the "RESPOND IN ... UNMISTAKABLY" phrasing described in section 10. For multilingual speech recognition, supplying language hints in the transcription configuration improves accuracy.

### Transcription

Enable input or output transcription when you need the words as text. You can improve accuracy by specifying the expected languages: the transcription configuration accepts an automatic-detection mode, an explicit list of candidate language codes (its hints), and a list of adaptation phrases that bias recognition toward domain-specific terms and names. (An older `language_codes` field also exists but is deprecated in favour of the auto and hints options.) Note that enabling transcription consumes additional tokens.

### Streaming audio for low latency

Do not buffer large chunks of audio before sending — buffering a full second adds a full second of delay. Instead, send small chunks of roughly 20 to 40 milliseconds. Because microphones typically record at 44.1 kHz or 48 kHz, resample the input down to 16 kHz before transmitting. On the playback side, maintain a buffer for the model's 24 kHz output stream. For video, lower the media resolution to reduce both token cost and latency.

### Managing turn-taking

The default voice activity detection gives natural barge-in out of the box; tune its sensitivities and timing thresholds to match your acoustic environment. If you need visibility into turn boundaries, enable explicit VAD signals; if you need full control, disable automatic detection and send activity markers yourself. Whenever you receive an interruption signal, stop playback at once and discard the queued audio, and undo any side effects associated with cancelled tool calls.

### Handling long conversations

Enable context-window compression for any conversation that might run long, since audio tokens accumulate at about 25 per second and the window is finite. Accept that compression discards old history. When you need to carry a lot of prior context into a session, prefer sending a single summary message rather than replaying every past turn, which frees the window for the live exchange; use turn-by-turn replay only for short contexts.

### Building for reliability

Configure transparent session resumption and persist the latest handle. Buffer the messages you send, prune them as the server acknowledges them, and follow the index discipline described in section 13 (start at 1, reset to 1 on each new connection). Listen for the `goAway` message and reconnect proactively before the connection's ten-minute limit. Catch `APIError` in both your sending and receiving loops and trigger the resumption flow when it occurs.

### Security and data governance

Use the backend-proxy architecture so that Cloud credentials never reach the client. If your application must guarantee zero data retention, do not enable session resumption, because resumption caches conversation data for up to 24 hours.

### Monitoring cost

Read `usage_metadata` as the conversation runs to keep track of token consumption, remembering that you pay for the full context on every turn.

---

<a name="17"></a>
## 17. Reference tables

### Enumerations

The values below are the documented options for each enumerated setting, with defaults noted.

| Enumeration | Values and notes |
|---|---|
| Response modality | `TEXT`, `IMAGE`, `AUDIO`, `VIDEO`. The native-audio model uses `AUDIO`. |
| Media resolution | `LOW` (about 64 tokens), `MEDIUM` (about 256 tokens), `HIGH` (about 256 tokens, with zoomed reframing). |
| Start-of-speech sensitivity | `HIGH` or `LOW`. Defaults to `LOW` on Vertex. |
| End-of-speech sensitivity | `HIGH` or `LOW`. Defaults to `LOW` on Vertex. |
| Activity handling | `START_OF_ACTIVITY_INTERRUPTS` (default, enables barge-in) or `NO_INTERRUPTION`. |
| Turn coverage | `TURN_INCLUDES_ONLY_ACTIVITY` (default), `TURN_INCLUDES_ALL_INPUT`, or `TURN_INCLUDES_AUDIO_ACTIVITY_AND_ALL_VIDEO`. |
| Function-response scheduling | `SILENT`, `WHEN_IDLE` (default), or `INTERRUPT`. Applies to non-blocking function calls. |
| Voice-activity signal type | Start-of-speech or end-of-speech. |
| Traffic type (Vertex) | `ON_DEMAND`, `ON_DEMAND_PRIORITY`, `ON_DEMAND_FLEX`. |
| Turn-complete reason | Includes a malformed function call, a rejected response, needing more input, prohibited input, a blocklist match, various generated-content safety blocks, and reaching the maximum regeneration count. |

### Fixed media formats

Input audio must be raw 16-bit PCM at 16 kHz, little-endian, sent with the MIME type `audio/pcm;rate=16000`. Output audio is raw 16-bit PCM at 24 kHz, little-endian. Video is supplied as individual JPEG frames at one frame per second, ideally no larger than 768×768 pixels.

---

<a name="18"></a>
## 18. Sources

**SDK source**, read locally: `google-genai` version 2.10.0 — the modules `live.py`, `_live_converters.py`, `types.py`, and `_api_client.py`.

**Google Cloud documentation** (cloud.google.com only):

- [Gemini 2.5 Flash with Gemini Live API (model page)](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-flash-live-api)
- [Get started with the Live API using WebSockets](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/live-api/get-started-websocket)
- [Start and manage live sessions](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/live-api/start-manage-session)
- [Configure Gemini capabilities](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/live-api/configure-gemini-capabilities)
- [Configure language and voice](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/live-api/configure-language-voice)
- [Send audio and video streams](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/live-api/send-audio-video-streams)
- [Best practices with Gemini Live API](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/live-api/best-practices)
- [Built-in tools for the Live API](https://cloud.google.com/vertex-ai/generative-ai/docs/live-api/tools)
- [Deployments and endpoints (locations)](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/locations)
- [How to use Gemini Live API Native Audio in Vertex AI (blog)](https://cloud.google.com/blog/topics/developers-practitioners/how-to-use-gemini-live-api-native-audio-in-vertex-ai)
- [Gemini Live API available on Vertex AI (blog)](https://cloud.google.com/blog/products/ai-machine-learning/gemini-live-api-available-on-vertex-ai)
