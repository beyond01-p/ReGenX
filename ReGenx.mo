
package ReGenX

  model Vehicle

    // User-configurable vehicle parameters
    parameter Real mass = 1500;
    parameter Real initialSpeed_kmh = 60;
    parameter Real desiredDeceleration = 3;

    // Convert initial speed from km/h to m/s
    parameter Real initialSpeed = initialSpeed_kmh / 3.6;

    // Calculate stopping time
    parameter Real stoppingTime =
      initialSpeed / desiredDeceleration;

    // Vehicle state variables
    Real speed(start=initialSpeed, fixed=true);
    Real position(start=0, fixed=true);

    // Simulation outputs
    output Real speed_kmh;
    output Real brakingForce;
    output Real actualDeceleration;

  equation

    // Vehicle speed changes during braking
    der(speed) =
      if time < stoppingTime then
        -desiredDeceleration
      else
        0;

    // Vehicle position
    der(position) = speed;

    // Convert speed back to km/h
    speed_kmh = speed * 3.6;

    // Calculate braking force using Newton's second law
    actualDeceleration =
      if time < stoppingTime then
        desiredDeceleration
      else
        0;

    brakingForce = mass * actualDeceleration;

  end Vehicle;

end ReGenX;
