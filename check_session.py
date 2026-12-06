from BeliefNPC.session import GameSession

game = GameSession.from_world_file("worlds/hollowPine.json")

def say(npc_id, text):
    record = game.step(text, npc_id=npc_id)
    d = record.decision
    print(f"\nYOU -> {npc_id}: {text}")
    print(f"  matched {d.matched_fact_id} (sim {d.similarity_score:.2f}), "
          f"stance {d.stance}, chose {d.chosen_action.value}")
    print(f"  {record.npc_response}")
    if record.newly_unlocked:
        print(f"  UNLOCKED: {record.newly_unlocked}")

# 1. Jack won't talk about the key before you know about it
game.move("front_porch"); game.move("stables")
say("jack", "Did you find a key?")

# 2. Sadie tells you Jack found one
game.move("front_porch"); game.move("great_hall"); game.move("guest_wing")
say("sadie", "Did Jack find a key?")
print("\nPlayer has learned:", game.known_player_facts)

# 3. Back to Jack: now he opens up
game.move("great_hall"); game.move("front_porch"); game.move("stables")
say("jack", "You found a key by the stables, didn't you?")