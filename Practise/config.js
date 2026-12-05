const SCENARIO_CONFIG = {
  eventTitle: "HackSphere · Relief & Ops Command",
  subtitle: "Reusable Frontend Template — Plug in any JSON / Scenario State",
  totalTokensRun: 1480,
  updateTokensLatest: 215,
  areas: [
    {
      id: "all",
      label: "All Areas",
      tag: "all",
      metricLabel: "Active Plan Status",
      metricValue: "5 Days Valid",
      summary: "Unified view across all operational domains and rules."
    },
    {
      id: "shelter",
      label: "Shelter",
      tag: "shelter",
      metricLabel: "Displaced Families",
      metricValue: "112 (Max Rule)",
      summary: "Camp capacity checks and separate women & children section (~70%)."
    },
    {
      id: "food",
      label: "Food",
      tag: "food",
      metricLabel: "Daily Ration",
      metricValue: "336 kg / day",
      summary: "3 kg per family/day using latest rate and restricted food pool."
    },
    {
      id: "transport",
      label: "Transport",
      tag: "transport",
      metricLabel: "Fleet & Routes",
      metricValue: "Detour Active",
      summary: "Weight limits enforced, closed road bypassed, cold-box van for meds."
    },
    {
      id: "medical",
      label: "Medical",
      tag: "medical",
      metricLabel: "Doctor Window",
      metricValue: "Until 6:00 PM",
      summary: "Medicine packs per person and cold-chain power for vaccines/insulin."
    },
    {
      id: "budget",
      label: "Budget",
      tag: "budget",
      metricLabel: "Fund Isolation",
      metricValue: "Zero Cross-Pool",
      summary: "Food, medical, and shelter/transport funds kept strictly separate."
    },
    {
      id: "shifts",
      label: "Volunteer Shifts",
      tag: "shifts",
      metricLabel: "Staffing Window",
      metricValue: "08:00–20:00 (2x6h)",
      summary: "Max 8h/day per volunteer and minimum volunteers per camp per shift."
    }
  ],
  decisions: [
    {
      area: "shelter",
      title: "Resolved Family Count to 112",
      detail: "Village count (112) overrides official list (96) per higher-count rule.",
      source: "Msg #1, #2, #11"
    },
    {
      area: "food",
      title: "Applied Latest Ration Rate (Rs 260/kg)",
      detail: "Superseded older Rs 220/kg rate and kept cost inside restricted food fund.",
      source: "Msg #3, #5, #6"
    },
    {
      area: "transport",
      title: "Blocked Heavy Trucks Past Dhok Bridge",
      detail: "Used pickup for BHU grounds and cold-box van with generator for medical supplies.",
      source: "Msg #7, #8, #9"
    }
  ],
  flaggedMessages: [
    {
      id: "MSG-12",
      status: "IRRELEVANT",
      sender: "TV news crew",
      text: "Can we film inside the School camp tomorrow for a story?",
      reason: "Non-operational media request; excluded from supply/shift allocation."
    },
    {
      id: "PRACTICE-WRONG",
      status: "REJECTED",
      sender: "Driver (Live Test)",
      text: "I will send the whole month of rations in one truck tomorrow.",
      reason: "Violates weight limit (~10,000 kg monthly ration vs 1,000 kg max truck payload)."
    }
  ],
  traceCalls: [
    {
      callNumber: 1,
      model: "openai/gpt-oss-20b",
      area: "reading",
      inputTokens: 420,
      outputTokens: 190,
      totalTokens: 610,
      inputPreview: "Batch messages #1-#12 (English + Roman Urdu) -> extract facts & conflicts",
      outputPreview: "{\"families_official\":96,\"families_village\":112,\"rate_latest\":260}"
    },
    {
      callNumber: 2,
      model: "openai/gpt-oss-20b",
      area: "transport",
      inputTokens: 210,
      outputTokens: 115,
      totalTokens: 325,
      inputPreview: "Parse route & vehicle constraints from messages #7, #8, #9",
      outputPreview: "{\"closed_past_bridge\":true,\"bhu_access\":\"pickup\",\"cold_box_required\":true}"
    },
    {
      callNumber: 3,
      model: "openai/gpt-oss-20b",
      area: "shifts",
      inputTokens: 195,
      outputTokens: 120,
      totalTokens: 315,
      inputPreview: "Parse volunteer count, hours cap, shift timings & doctor hours (#9, #10)",
      outputPreview: "{\"volunteers\":24,\"max_hours\":8,\"shifts\":2,\"doctor_cutoff\":\"18:00\"}"
    }
  ]
};
