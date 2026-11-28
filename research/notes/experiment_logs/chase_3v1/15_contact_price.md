# 15_contact_price

**Question:** Do three weak pursuers catch more (`caught_e`) when a collision between two pursuers costs them less?
**Setup:** `chase`, preset `apf_3v1_weak`: three pursuers with a weak drone of 4 m/s learn to catch one evader, and the APF pilot flies the evader.
**Test:** What a collision between two pursuers costs, three configs. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/15_contact_price.sh`, 6 jobs.
