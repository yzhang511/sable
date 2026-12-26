"""Extract visible left-camera tongue samples for the neuron panel."""

# Rows manually traced in the five sampled frames with positive tongue tracking.
# Each pair is the inclusive horizontal extent of the tongue in a 320px image.
MASKS = {
    1: (107, [(52,54),(51,53),(50,52),(49,51),(49,50),(48,49)]),
    3: (106, [(49,53),(48,52),(47,50),(46,47)]),
    17: (107, [(51,54),(50,53),(49,51),(47,49),(46,47),(46,46)]),
    27: (107, [(51,54),(49,53),(48,51),(47,49),(46,48),(46,46)]),
    37: (104, [(49,52),(48,51),(47,50),(46,49),(46,47)]),
}
