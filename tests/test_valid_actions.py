"""
Masking rules: advance(i) invalid while its dispenser is busy; a finished cup blocks its
dispenser; pre_shot invalid when COFFEE is busy or the buffer is full; wait is always valid.
Also: 1000 random-policy episodes run without errors.
"""
