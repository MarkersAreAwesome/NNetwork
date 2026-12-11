--!native
--!strict

local curves: {[string]: {Activation: (number) -> number, Derivative: (number) -> number}} = {
	SoftPlus = {
		Activation = function(x: number): number
			return math.log(1 + math.exp(x))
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

local function matmul(t1: {number}, t2: {number}, m: number, n: number, p: number, o: {number})
	for i = 1, m do
		for k = 1, p do
			local sum = 0
			for j = 1, n do
				sum += t1[(i - 1) * n + j] * t2[(j - 1) * p + k]
			end
			o[(i - 1) * p + k] = sum
		end
	end
end

local function tp(t: {number}, m: number, n: number, o: {number})
	for i = 1, n do
		for j = 1, m do
			o[(i - 1) * m + j] = t[(j - 1) * n + i]
		end
	end
end

local function mse(t1: {number}, t2: {number}): number
	local sum = 0
	for i = 1, #t1 do
		sum += (t1[i] - t2[i])^2
	end
	return sum / #t1
end

local function sgd(n: number, g: number, lr: number): number
	return n - (lr * g)
end

local function mata(t1: {number}, t2: {number}, m: number, n: number, o: {number})
	for i = 1, m do
		for j = 1, n do
			o[(i - 1) * n + j] = t1[(i - 1) * n + j] + t2[(i - 1) * n + j]
		end
	end
end

local function mats(t1: {number}, t2: {number}, m: number, n: number, o: {number})
	for i = 1, m do
		for j = 1, n do
			o[(i - 1) * n + j] = t1[(i - 1) * n + j] - t2[(i - 1) * n + j]
		end
	end
end

local function matm(t1: {number}, t2: {number}, m: number, n: number, o: {number})
	for i = 1, m do
		for j = 1, n do
			o[(i - 1) * n + j] = t1[(i - 1) * n + j] * t2[(i - 1) * n + j]
		end
	end
end

local function map<T>(t: {T}, f: (T) -> T, o: {T})
	for i = 1, #t do
		o[i] = f(t[i])
	end
end

local function fwdp(x: {number}, l: {number}, w: {{number}}, b: {{number}}, f: (number) -> number): ({number},  {[string]: {[number]: {number}}})
	local cache = {} :: {[string]: {[number]: {number}}}
	local a = {}
	local aL = x
	cache.a = {}
	cache.z = {}
	for i = 1, #l do
		cache.a[i] = {}
		cache.z[i] = {}
	end
	cache.a[1] = table.clone(x)
	for i = 1, #w do
		local layer = w[i]
		matmul(aL, layer, 1, l[i], l[i + 1], a)
		mata(table.clone(a), b[i], 1, l[i + 1], a)
		cache.z[i] = table.clone(a)
		map(table.clone(a), f, a)
		cache.a[i + 1] = table.clone(a)

		aL = a
		a = {}
	end
	return aL, cache
end

local function bckp(cache: {[string]: {[number]: {number}}}, d: (number) -> number, y: {number}, l: {number}, w: {[number]: {number}}): {[number]: {[string]: {number}}}
	local x = cache.a[1]
	local r = {} :: {[number]: {[string]: {number}}}

	local a = cache.a[#l]
	local aL = cache.a[#l - 1]
	local zL = cache.z[#l - 1]
	local o1, o2, o3, dZ, dW = {}, {}, {}, {}, {}

	r[#l - 1] = {}

	mats(a, y, 1, #y, o1)
	map(o1, function(t: number) return t*2/#y end, o2)
	map(zL, d, o3)
	matm(o2, o3, 1, #zL, dZ)
	matmul(aL, dZ, #aL, 1, #dZ, dW)

	r[#l - 1].dW = dW
	r[#l - 1].dZ = table.clone(dZ)

	for i = #l - 1, 2, -1 do
		local aL = cache.a[i - 1]
		local zL = cache.z[i - 1]
		r[i - 1] = {}

		local o1, o2, o3, dW = {}, {}, {}, {}
		tp(w[i], l[i], l[i + 1], o1)
		matmul(o1, dZ, l[i], l[i + 1], 1, o2)
		map(zL, d, o3)
		matm(o2, o3, 1, l[i], dZ)
		matmul(aL, dZ, #aL, 1, #dZ, dW)

		r[i - 1].dW = dW
		r[i - 1].dZ = table.clone(dZ)

	end
	return r
end

script.Parent:BindToMessageParallel("Train", function(w: {{number}}, b: {{number}}, l: {number}, a: string, d: {{[string]: {number}}}, o: {[string]: number}, e: BindableEvent)
	local f = curves[a].Activation
	local dv = curves[a].Derivative
	local n = o.StopFactor or 1
	local loss = 0
	local lastLoss = 1
	local bestLoss = 1
	local bW: {[number]: {[string]: any}} = {}
	local bB: {[number]: {{number}}} = {}
	for i = 1, o.Epochs do
		for j = 1, #d do
			local de = d[j]

			local x = de.X
			local y = de.Y

			local p, cache = fwdp(x, l, w, b, f)
			lastLoss = mse(p, y)
			loss += lastLoss
			local g = bckp(cache, dv, y, l, w)

			for k = 1, #w do
				for m = 1, #w[k] do
					w[k][m] = sgd(w[k][m], g[k].dW[m], o.LearningRate)
				end
			end

			for k = 1, #b do
				for m = 1, #b[k] do
					b[k][m] = sgd(b[k][m], g[k].dZ[m], o.LearningRate)
				end
			end
		end
		if i * n % 1000 == 0 then
			print("Average loss: " .. tostring(loss/(1000*#d)))
			local a = fwdp(d[math.random(1, #d)].X, l, w, b, f)
			print(a)
			loss = 0
			if lastLoss < bestLoss then
				bestLoss = lastLoss
				local r, r2 = {L = bestLoss, D = {}}, {L = bestLoss, D = {}}
				for i = 1, #w do
					table.insert(r.D, table.clone(w[i]))
					table.insert(r2.D, table.clone(b[i]))
				end
				table.insert(r, bW)
				table.insert(r2, bB)
			end
		end
		if i * n % 50 == 0 then
			task.wait()
		end
	end

	e:Fire(w, b, {
		TotalEpochs = o.Epochs,
		FinalLoss = lastLoss,
		BestLoss = bestLoss,
		BackupWeights = bW,
		BackupBiases = bB
	})
end)

script.Parent:BindToMessageParallel("Predict", function(x, w, b, l, a, be: BindableEvent) -- ill type it out later okay
	local f = curves[a].Activation
	local p = fwdp(x, l, w, b, f)
	be:Fire(p)
end)
