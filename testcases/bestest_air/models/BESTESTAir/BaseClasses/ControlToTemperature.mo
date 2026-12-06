within BESTESTAir.BaseClasses;
model ControlToTemperature
  "Convert a control signal to a supply air temperature setpoint"
  parameter Modelica.SIunits.Temperature TFul
    "Supply air temperature at full control signal (u = 1)";
  Modelica.Blocks.Interfaces.RealInput u "Control signal"
    annotation (Placement(transformation(extent={{-140,-20},{-100,20}})));
  Modelica.Blocks.Interfaces.RealInput TZer(unit="K")
    "Supply air temperature at zero control signal (u = 0)"
    annotation (Placement(transformation(extent={{-140,-80},{-100,-40}})));
  Modelica.Blocks.Interfaces.RealOutput T(unit="K") "Supply air temperature"
    annotation (Placement(transformation(extent={{100,-10},{120,10}})));
equation
  T = TZer + u*(TFul - TZer);
  annotation (Icon(coordinateSystem(preserveAspectRatio=false)), Diagram(
        coordinateSystem(preserveAspectRatio=false)),
    Documentation(info="<html>
<p>
Linear map from a control signal <code>u</code> in [0, 1] to a supply air
temperature setpoint between <code>TZer</code> (at <code>u = 0</code>) and
<code>TFul</code> (at <code>u = 1</code>). <code>TZer</code> is an input so
that the zero-load supply temperature follows the active zone setpoint.
</p>
</html>"));
end ControlToTemperature;
