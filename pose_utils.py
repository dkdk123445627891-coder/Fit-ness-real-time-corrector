import math

def angle_2d(a, b, c):
    bax, bay = a[0]-b[0], a[1]-b[1]
    bcx, bcy = c[0]-b[0], c[1]-b[1]
    dot = bax*bcx + bay*bcy
    ma = math.hypot(bax, bay)
    mc = math.hypot(bcx, bcy)
    if ma == 0 or mc == 0:
        return 0.0
    cosv = max(-1.0, min(1.0, dot/(ma*mc)))
    return math.degrees(math.acos(cosv))

def line_angle_from_vertical(a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    return abs(math.degrees(math.atan2(dx, dy)))

def line_angle_from_horizontal(a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    return abs(math.degrees(math.atan2(dy, dx)))

def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def midpoint(a, b):
    return ((a[0]+b[0])/2, (a[1]+b[1])/2)

class EMA:
    def __init__(self, alpha=0.35):
        self.alpha = alpha
        self.state = {}

    def update(self, name, value):
        if name not in self.state:
            self.state[name] = value
            return value
        old = self.state[name]
        if isinstance(value, tuple):
            new = (
                self.alpha*value[0] + (1-self.alpha)*old[0],
                self.alpha*value[1] + (1-self.alpha)*old[1]
            )
        else:
            new = self.alpha*value + (1-self.alpha)*old
        self.state[name] = new
        return new
