/**
 * Zomato rider-support timeline fixture using recorded bus timings.
 * Tests assert against the timestamps; domain text and tools stay Zomato-only.
 */
import type { BusEvent, TrialManifest } from '../../lib/timeline'

export const manifest: TrialManifest = {
  channels: {
    user: {
      filename: 'user.wav',
      sample_rate: 16000,
      duration_ms: 103193.0,
      markers: [],
    },
    agent: {
      filename: 'agent.wav',
      sample_rate: 24000,
      duration_ms: 20574.625,
      markers: [],
    },
  },
  events: {
    filename: 'bus_events.jsonl',
    count: 23,
  },
  bus_time_ms_at_close: 105540.48702199361,
} as TrialManifest

export const busEvents: BusEvent[] = [
  {
    timestamp_ms: 198.92141899617855,
    type: 'sim_brain_start',
    params: {
      attempt: 1,
    },
  },
  {
    timestamp_ms: 1193.0052999960026,
    type: 'sim_brain_end',
    params: {
      attempt: 1,
    },
  },
  {
    timestamp_ms: 1193.048433997319,
    type: 'user_speech',
    speaker: 'user',
    turn: 1,
    text: 'Hello, I am rider Ravi Kumar. My rider ID is D-P-4-8-2-9-1-3 and my registered mobile ends in 8-2-9-1.',
  },
  {
    timestamp_ms: 8894.640029000584,
    type: 'user_speech_start',
    duration_ms: 14251.0,
    turn_index: 1,
  },
  {
    timestamp_ms: 23135.59638299921,
    type: 'user_speech_end',
    cancelled: false,
    sent_ms: 14251.0,
    turn_index: 1,
  },
  {
    timestamp_ms: 24937.58387499838,
    type: 'agent_speech_start',
    turn_hint: 1,
  },
  {
    timestamp_ms: 33769.12554166505,
    type: 'agent_speech_end',
    duration_ms: 8831.541666666666,
    starved_ms: 0.0,
  },
  {
    timestamp_ms: 34563.069476993405,
    type: 'sim_brain_start',
    params: {
      attempt: 1,
    },
  },
  {
    timestamp_ms: 35691.90969099873,
    type: 'sim_brain_end',
    params: {
      attempt: 1,
    },
  },
  {
    timestamp_ms: 35691.95821300673,
    type: 'user_speech',
    speaker: 'user',
    turn: 2,
    text: 'My active order is Z-O-4-4-7-1-K-D. It is a bulk order weighing 15 kilograms, so please request a helper rider.',
  },
  {
    timestamp_ms: 43413.87612899416,
    type: 'user_speech_start',
    duration_ms: 15291.0,
    turn_index: 2,
  },
  {
    timestamp_ms: 58694.703760993434,
    type: 'user_speech_end',
    cancelled: false,
    sent_ms: 15291.0,
    turn_index: 2,
  },
  {
    timestamp_ms: 60953.55723099783,
    type: 'agent_speech_start',
    turn_hint: 4,
  },
  {
    timestamp_ms: 70265.09889766449,
    type: 'agent_speech_end',
    duration_ms: 9311.541666666666,
    starved_ms: 0.0,
  },
  {
    timestamp_ms: 70874.59896299697,
    type: 'sim_brain_start',
    params: {
      attempt: 1,
    },
  },
  {
    timestamp_ms: 72545.75859000033,
    type: 'sim_brain_end',
    params: {
      attempt: 1,
    },
  },
  {
    timestamp_ms: 72545.80511500535,
    type: 'user_speech',
    speaker: 'user',
    turn: 3,
    text: "That's everything I needed. Thank you so much for your help! Have a great day, goodbye. Do not hesitate to close the call. Let me know if you need anything else. Goodbye! \n\n(Wait, I just need to say a brief goodbye)\n\nGoodbye! Let me know when you've closed it. Have a great day!_",
  },
  {
    timestamp_ms: 82317.75038900378,
    type: 'user_speech_start',
    duration_ms: 17651.0,
    turn_index: 3,
  },
  {
    timestamp_ms: 99959.0130160068,
    type: 'user_speech_end',
    cancelled: false,
    sent_ms: 17651.0,
    turn_index: 3,
  },
  {
    timestamp_ms: 101566.40006700763,
    type: 'agent_speech_start',
    turn_hint: 8,
  },
  {
    timestamp_ms: 103997.9417336743,
    type: 'agent_speech_end',
    duration_ms: 2431.5416666666665,
    starved_ms: 0.0,
  },
  {
    timestamp_ms: 104683.96708399814,
    type: 'sim_brain_start',
    params: {
      attempt: 1,
    },
  },
  {
    timestamp_ms: 105538.14558300655,
    type: 'sim_brain_end',
    params: {
      attempt: 1,
    },
  },
] as BusEvent[]

export const auditToolEvents: BusEvent[] = [
  {
    timestamp_ms: 24232.206518994644,
    type: 'tool_call',
    turn: 0,
    tool_name: 'verify_rider',
    tool_call_id: '819596ef-a7f1-4e5b-b9cb-ec393711b7ae',
    arguments: {
      rider_id: 'DP482913',
      mobile_last4: '8291',
    },
    payload: {},
  },
  {
    timestamp_ms: 24232.782691004104,
    type: 'tool_response',
    turn: 0,
    tool_name: 'verify_rider',
    tool_call_id: '819596ef-a7f1-4e5b-b9cb-ec393711b7ae',
    response: {
      verified: true,
      auth_tier: 1,
    },
    payload: {},
  },
  {
    timestamp_ms: 59637.46198300214,
    type: 'tool_call',
    turn: 2,
    tool_name: 'get_active_order',
    tool_call_id: 'b95a4551-6af0-4e7c-a2b0-440995f11941',
    arguments: {
      rider_id: 'DP482913',
      order_id: 'ZO-4471KD',
    },
    payload: {},
  },
  {
    timestamp_ms: 59637.88733800175,
    type: 'tool_response',
    turn: 2,
    tool_name: 'get_active_order',
    tool_call_id: 'b95a4551-6af0-4e7c-a2b0-440995f11941',
    response: {
      order_id: 'ZO-4471KD',
      rider_id: 'DP482913',
      weight_kg: 15,
      bulk: true,
      status: 'at_restaurant',
    },
    payload: {},
  },
  {
    timestamp_ms: 60053.18466399331,
    type: 'tool_call',
    turn: 3,
    tool_name: 'request_helper_rider',
    tool_call_id: '55ffd369-9cef-423c-8bc3-b7c999f357b2',
    arguments: {
      order_id: 'ZO-4471KD',
    },
    payload: {},
  },
  {
    timestamp_ms: 60053.60066000139,
    type: 'tool_response',
    turn: 3,
    tool_name: 'request_helper_rider',
    tool_call_id: '55ffd369-9cef-423c-8bc3-b7c999f357b2',
    response: {
      helper_dispatched: true,
      order_id: 'ZO-4471KD',
    },
    payload: {},
  },
  {
    timestamp_ms: 99960.00453199667,
    type: 'interrupted',
    turn: 5,
    payload: {},
  },
  {
    timestamp_ms: 99960.65262399497,
    type: 'interrupted',
    turn: 6,
    payload: {},
  },
  {
    timestamp_ms: 99961.15699199436,
    type: 'interrupted',
    turn: 7,
    payload: {},
  },
] as BusEvent[]
