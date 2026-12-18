import math


class EarlyStopping:
    """Maximize validation Dice; patience counts completed non-improving epochs."""
    def __init__(self, enabled=False, patience=15, min_delta=0.0):
        if patience < 1 or min_delta < 0:
            raise ValueError('Invalid early stopping configuration')
        self.enabled, self.patience, self.min_delta = enabled, patience, min_delta
        self.best, self.bad_epochs, self.stopped = -1.0, 0, False

    def update(self, score):
        if not math.isfinite(score):
            raise FloatingPointError('Nonfinite early stopping metric')
        if not self.enabled:
            return False
        if score > self.best + self.min_delta:
            self.best, self.bad_epochs = float(score), 0
        else:
            self.bad_epochs += 1
        self.stopped = self.bad_epochs >= self.patience
        return self.stopped

    def state_dict(self):
        return dict(best=self.best, bad_epochs=self.bad_epochs, stopped=self.stopped)

    def load_state_dict(self, state):
        self.best, self.bad_epochs, self.stopped = state['best'], state['bad_epochs'], state['stopped']
