# AuraStream Cross-Channel Labeling Guide

Use this guide when filling out `data/labels_template.json` (50 messages across `call`, `sms`, `x`, `telegram`, and `instagram`).

## Fields to Fill

For each object in `data/labels_template.json`, replace the blank values on these three fields:

1. **`is_report`** (`true` or `false`)
   - **`true`**: The message describes a real disaster, emergency, physical hazard, infrastructure/property damage, injuries/casualties, rescue need, or active disaster-relief/evacuation coordination.
   - **`false`**: Casual chatter, advertisements/spam, unrelated news, jokes, opinions, unverified conspiracy claims, or routine status check-ins with no active incident.

2. **`incident_type`** (must be one of the 8 exact strings below)
   - **`flood`**: Overflowing water, flash floods, hurricanes/storm flooding, waterlogged streets or buildings, or people stranded by rising water needing boats.
   - **`fire`**: Active fires, wildfires, building/warehouse/electrical fires, smoke plumes, or explosions with fire.
   - **`landslide`**: Landslides, mudslides, rockfalls, or earth/debris blocking roads or burying buildings.
   - **`accident`**: Vehicle, road, rail, air, or water/boat collisions, crashes, derailments, or capsizing.
   - **`building_collapse`**: Collapsed or crumbling buildings, roofs, walls, or bridges (including earthquake structural collapse).
   - **`medical`**: Injuries, casualties, medical distress, or urgent ambulance requests when no specific hazard above is primary.
   - **`other`**: Real disasters, hazards, or humanitarian relief/evacuation notices that do not fit the categories above (e.g., downed power lines, storm damage, fallen trees/poles, chemical leaks).
   - **`none`**: Not a disaster, emergency, or hazard (`is_report` MUST be `false`).

3. **`location_text`** (`string` or `null`)
   - Copy the specific street, neighborhood, landmark, highway, town, or city explicitly mentioned in `text` (e.g., `"Aluva market"`, `"NH-66 near Cherthala"`, `"Houston"`).
   - Set to `null` (JSON `null`, not `"none"`) if no location is mentioned in the message.

## Consistency Tips
- If `is_report` is `false`, always set `incident_type` to `"none"`.
- If a message describes two things (e.g., landslide blocking a road and someone needing an ambulance), pick the **primary physical disaster/hazard** (`"landslide"`).
- Do not guess a `location_text` that is not written in `text`.
