"""Capture CAN7 where the operator placed it; no hardware imports or fixed angle."""


def current_motor7_hold_type(base_class, packet_builder):
    """Refresh the raw holder's target immediately before its enable command.

    The vendor calls verify_position during construction and again at start.
    Both callbacks capture the live encoder and set the holding gains instead
    of comparing against a previous position. Transport and STATE checks remain.
    """
    class CurrentMotor7Hold(base_class):
        def verify_position(self):
            current = self.read_parameter(80)
            packet = packet_builder(current, self.pmax, self.vmax, self.tmax,
                                    kp=20., kd=1.5)
            self.target = current
            self.packet = packet
            return current

    return CurrentMotor7Hold
