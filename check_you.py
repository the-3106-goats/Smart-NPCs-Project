from BeliefNPC.session import GameSession

tests = [  # (npc, location, question, fact it should match or None)
    ("jack", "stables", "Did you find a key?", "jack_found_key"),
    ("strauss", "great_hall", "Where were you at midnight?", "strauss_in_study_midnight"),
    ("soap", "front_porch", "Did you fall asleep on watch?", "soap_fell_asleep"),
    ("micah", "bar", "Did you argue with Dutch at dinner?", "micah_argued_with_dutch"),
    ("sadie", "guest_wing", "What were you doing last night?", "sadie_cleaning_rifles"),
    ("arthur", "study", "Who taught you to play the piano?", None),
    ("strauss", "great_hall", "What's your favourite colour?", None),
]
for threshold in (0.15, 0.25, 0.35):
    ok = 0
    for npc, location, question, expected in tests:
        game = GameSession.from_world_file("worlds/hollowPine.json")
        game.retriever.contentThreshold = threshold
        game.current_location_id = location
        got = game.step(question, npc_id=npc).decision.matched_fact_id
        ok += got == expected
        print(f"  {threshold}  {npc:<8} {str(got):<28} expected {expected}")
    print(f"threshold {threshold}: {ok}/{len(tests)} correct\n")