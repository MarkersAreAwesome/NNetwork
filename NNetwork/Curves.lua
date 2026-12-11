--!strict

local module: {[string]: {Activation: (number) -> number, Derivative: (number) -> number}} = {
	SoftPlus = {
		Activation = function(x: number): number
			return math.log(1 + math.exp(x)) -- will fix overflow later
		end,
		Derivative = function(x: number): number
			return 1/(1 + math.exp(-x))
		end,
	},
	ReLU = {
		Activation = function(x: number): number
			return math.max(0, x)
		end,
		Derivative = function(x: number): number
			return x > 0 and 1 or 0
		end,
	},
	LeakyReLU = {
		Activation = function(x: number): number
			return math.max(0.01*x, x)
		end,
		Derivative = function(x: number): number
			return x > 0 and 1 or 0.01
		end,
	},
	Sigmoid = {
		Activation = function(x: number): number
			return 1/(1 + math.exp(-x))
		end,
		Derivative = function(x: number): number
			local s = 1/(1 + math.exp(-x))
			return s*(1 - s)
		end,
	},
	TanH = {
		Activation = function(x: number): number
			return (math.exp(x) - math.exp(-x))/(math.exp(x) + math.exp(-x))
		end,
		Derivative = function(x: number): number
			local t = (math.exp(x) - math.exp(-x))/(math.exp(x) + math.exp(-x))
			return 1 - t^2
		end,
	},
}

return module
